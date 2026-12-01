"""Object-conditioned SAM 3: ask SAM for each known object instead of matching anonymous masks afterwards.

Every object owns a few 3D points on its surface (<= --k). Per frame t:
  1 query     objects whose points are in view (depth test: not hidden behind a nearer surface; points seen through =
              the object is not there) are queried, all at once: SAM 3 gets each object's visible points as one
              multi-point prompt and returns that object's mask (the id is known before the mask exists)
  2 verify    kept if the mask has >= --min_px pixels, object score > 0, predicted IoU >= --min_q and appearance
              (mask-pooled SAM 3 tracker features vs the object's bank) >= --veto; two objects with masks of IoU
              >= --dup: the older keeps it
  3 follow    a found object's points stay while >= --keep_frac of them are still on its (eroded) mask; otherwise those
              still inside are kept and the rest re-sampled from the mask, lifted with the frame's depth: points move
              with moving objects but do not drift with the mask's extent
  4 discover  pixels no object mask covers get single-point prompts (one per --cell px); their masks (best of 3,
              predicted IoU >= 0.7, stability >= 0.6, NMS) not overlapping a found object (> --dup) are either an
              object not queried this frame that looks like it (bank cos >= --reid, ahead by --margin: re-entry) or a
              new object (predicted IoU >= --min_conf)
An object gets its output id once found in --min_frames frames. Writes sam31/<tag>/merged like the linkers.
"""

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from assoc_dyn import save
from export_viewer import load_valid_mask, unproject
from sam_points import Sam

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504


def fps2d(pts, k, rng):
    """k pixels of pts (n, 2) spread farthest-first."""
    if len(pts) <= k:
        return np.arange(len(pts))
    sel = [int(rng.integers(len(pts)))]
    d = ((pts - pts[sel[0]]) ** 2).sum(1)
    while len(sel) < k:
        i = int(d.argmax()); sel.append(i); d = np.minimum(d, ((pts - pts[i]) ** 2).sum(1))
    return np.array(sel)


@torch.no_grad()
def query(sam, P, L, ix):
    """Multi-point prompts P (B, N, 2) in image px, labels L (B, N) (1 = point, -1 = padding): one mask each
    (at rows / cols ix), predicted IoU, object score logit."""
    pred = sam.model.inst_interactive_predictor
    ixt = torch.as_tensor(ix, device=pred.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mi, uc, lb, ub = pred._prep_prompts(P, L, None, None, True)
        se, de = pred.model.sam_prompt_encoder(points=(uc, lb), boxes=None, masks=None)
        lo, q, tok, osc = pred.model.sam_mask_decoder(
            image_embeddings=pred._features["image_embed"][-1].unsqueeze(0),
            image_pe=pred.model.sam_prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=se,
            dense_prompt_embeddings=de, multimask_output=False, repeat_image=len(P) > 1,
            high_res_features=[f[-1].unsqueeze(0) for f in pred._features["high_res_feats"]])
        m = pred._transforms.postprocess_masks(lo[:, :1], pred._orig_hw[-1])[:, 0] > pred.mask_threshold
    return m[:, ixt][:, :, ixt], q[:, 0].float(), osc[:, 0].float()


def pooled(fmap, masks):
    """Mask-pooled, L2-normalised features: fmap [C, g, g], masks [n, S, S] bool (GPU) -> [n, C] numpy."""
    g = fmap.shape[1]
    w = F.adaptive_avg_pool2d(masks.float()[None], g)[0].flatten(1)
    w = w / w.sum(1, keepdim=True).clamp(min=1e-6)
    f = (w @ fmap.float().flatten(1).T).float().cpu().numpy()
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-6)


def main(args):
    run = Path(args.output) / args.name
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
    n_fr = args.frames or len(c2w)
    valid = load_valid_mask(run / "valid_mask.png", S, S)
    sam = Sam("cuda")
    rng = np.random.default_rng(0)
    pts, bank, seen, born, last = {}, {}, [], {}, {}           # object -> 3D points / appearance / frames / first / last
    rid, frames, log, tm = {}, [], collections.Counter(), collections.Counter()
    for t in range(n_fr):
        t0 = time.time()
        z = np.load(run / f"da3/results_output/frame_{t}.npz")
        D, K = z["depth"], z["intrinsics"]
        X = unproject(D, K, c2w[t])
        img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")
        sc = img.size[0] / S
        ix = ((np.arange(S) + 0.5) * img.size[0] / S).astype(int)
        sam.set(img)
        fmap = sam.maps["s2"]
        tm["load+encode"] += time.time() - t0; t0 = time.time()
        # 1 query every object whose points are in view
        w2c = np.linalg.inv(c2w[t])
        objs, P, L = [], [], []
        for o, Q in pts.items():
            pc = Q @ w2c[:3, :3].T + w2c[:3, 3]; zz = pc[:, 2]
            u = pc[:, 0] / np.maximum(zz, 1e-6) * K[0, 0] + K[0, 2]; v = pc[:, 1] / np.maximum(zz, 1e-6) * K[1, 1] + K[1, 2]
            inn = (zz > 0.05) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
            ui, vi = u.astype(int).clip(0, S - 1), v.astype(int).clip(0, S - 1)
            inn &= valid[vi, ui]
            if not inn.any():
                continue
            d = D[vi, ui]; tol = 0.05 + args.tol_rel * zz
            vis = inn & (d > 0) & (np.abs(d - zz) <= tol)
            thru = inn & (d > zz + tol)
            if thru.sum() >= 3 and thru.sum() >= 2 * vis.sum():   # clearly seen through: it is not here (any more)
                log["seen through"] += 1
                continue
            if vis.sum() < args.min_vis:
                continue
            uv = np.stack([u[vis], v[vis]], 1)[:args.k] * sc
            pad = args.k - len(uv)
            objs.append(o)
            P.append(np.concatenate([uv, np.zeros((pad, 2))]) if pad else uv)
            L.append(np.r_[np.ones(len(uv)), -np.ones(pad)])
        found = {}                                        # object -> mask (GPU)
        if objs:
            Pn, Ln = np.stack(P).astype(np.float32), np.stack(L).astype(np.int32)
            ms, qs, os_ = [], [], []
            for b in range(0, len(objs), args.batch):
                m, q, osc = query(sam, Pn[b:b + args.batch], Ln[b:b + args.batch], ix)
                ms.append(m); qs.append(q); os_.append(osc)
            M, Qv, Ov = torch.cat(ms), torch.cat(qs), torch.cat(os_)
            area = M.sum((1, 2))
            ok = ((area >= args.min_px) & (Ov > 0) & (Qv >= args.min_q)).cpu().numpy()
            feats = pooled(fmap, M)
            # 2 verify appearance; duplicates: the older object keeps the mask
            cand = []
            for j, o in enumerate(objs):
                if not ok[j]:
                    log["query rejected"] += 1; continue
                if o in bank and float((bank[o] @ feats[j]).max()) < args.veto:
                    log["appearance veto"] += 1; continue
                cand.append(j)
            cand.sort(key=lambda j: born[objs[j]])
            small = M[:, ::4, ::4].reshape(len(objs), -1).float()
            kept = []
            for j in cand:
                if kept:
                    inter = small[kept] @ small[j]
                    iou = inter / (small[kept].sum(1) + small[j].sum() - inter).clamp(min=1)
                    if (iou >= args.dup).any():
                        log["duplicate"] += 1; continue
                kept.append(j)
            for j in kept:
                o = objs[j]; found[o] = M[j]
                f = feats[j]
                if (bank[o] @ f).max() < args.diverse:
                    bank[o] = np.concatenate([bank[o], f[None]])[-args.bank:]
            log["found"] += len(kept)
        tm["query"] += time.time() - t0; t0 = time.time()
        # 4 discover in what no object covers
        cover = torch.zeros((S, S), dtype=torch.bool, device="cuda")
        for m in found.values():
            cover |= m
        free = (~cover.cpu().numpy()) & valid & (D > 0)
        gy, gx = np.mgrid[args.cell // 2:S:args.cell, args.cell // 2:S:args.cell]
        sel = free[gy, gx]
        new_masks = []
        if sel.any():
            p1 = np.stack([gx[sel], gy[sel]], 1).astype(np.float64)
            out = [sam.predict(p1[b:b + 256] * sc, ix, best=0.6) for b in range(0, len(p1), 256)]
            Md, Qd = torch.cat([o_[0] for o_ in out]), torch.cat([o_[1] for o_ in out])
            area = Md.sum((1, 2))
            order = torch.nonzero((Qd >= 0.7) & (area >= args.min_px)).flatten()
            order = order[torch.argsort(-Qd[order])]
            sm = Md[order][:, ::4, ::4].reshape(len(order), -1).float()
            cs = cover[::4, ::4].reshape(-1).float()
            keep_d = []
            for a in range(len(order)):
                ov = (sm[a] * cs).sum() / sm[a].sum().clamp(min=1)
                if ov > args.dup:                          # mostly an object we already found
                    continue
                if keep_d:
                    inter = sm[keep_d] @ sm[a]
                    if (inter / (sm[keep_d].sum(1) + sm[a].sum() - inter).clamp(min=1) >= 0.8).any():
                        continue
                keep_d.append(a)
            if keep_d:
                Mk = Md[order[keep_d]]; Qk = Qd[order[keep_d]]
                fk = pooled(fmap, Mk)
                gone = [o for o in bank if o not in found and o in rid]
                for a in range(len(keep_d)):
                    o = None
                    if gone:
                        c = np.array([float((bank[x] @ fk[a]).max()) for x in gone]); top = np.argsort(-c)[:2]
                        if c[top[0]] >= args.reid and (len(top) < 2 or c[top[0]] - c[top[1]] >= args.margin):
                            o = gone[top[0]]; gone.pop(top[0]); log["re-entry"] += 1
                    if o is None:
                        if float(Qk[a]) < args.min_conf:
                            continue
                        o = len(seen); seen.append(0); born[o] = t; bank[o] = fk[a][None]; log["new"] += 1
                    found[o] = Mk[a]
        tm["discover"] += time.time() - t0; t0 = time.time()
        # 3 follow: refresh each found object's points from its mask; output label map (big first)
        lab = np.zeros((S, S), np.uint16); assign = {}
        items = sorted(found.items(), key=lambda kv: -int(kv[1].sum()))
        for k, (o, m) in enumerate(items):
            mk = m.cpu().numpy()
            lab[mk] = k + 1
            seen[o] += 1; last[o] = t
            if seen[o] >= args.min_frames and o not in rid:
                rid[o] = len(rid) + 1
            inner = ndimage.binary_erosion(mk, iterations=3) & valid & (D > 0)
            if inner.sum() < args.k:
                inner = mk & valid & (D > 0)
            old = pts.get(o)
            keep_pts = []
            if old is not None:
                pc = old @ w2c[:3, :3].T + w2c[:3, 3]; zz = pc[:, 2]
                u = (pc[:, 0] / np.maximum(zz, 1e-6) * K[0, 0] + K[0, 2]).astype(int); v = (pc[:, 1] / np.maximum(zz, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
                okp = (zz > 0.05) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
                okp[okp] = inner[v[okp], u[okp]] & (np.abs(D[v[okp], u[okp]] - zz[okp]) <= 0.05 + args.tol_rel * zz[okp])
                keep_pts = list(old[okp])
            if old is not None and len(keep_pts) >= args.keep_frac * len(old):
                pts[o] = old                               # still on it: points stay (no drift with the mask's extent)
                assign[k + 1] = o
                continue
            need = args.k - len(keep_pts)
            if need > 0:
                yy, xx = np.nonzero(inner)
                if len(yy):
                    pick = fps2d(np.stack([xx, yy], 1).astype(np.float64), need, rng)
                    keep_pts += list(X[yy[pick], xx[pick]])
            if keep_pts:
                pts[o] = np.array(keep_pts[:args.k])
            assign[k + 1] = o
        frames.append((lab, {k: rid.get(o, 0) for k, o in assign.items()}))
        sam.clear()
        tm["follow"] += time.time() - t0
        if (t + 1) % 50 == 0:
            print(f"frame {t + 1}/{n_fr}: {len(seen)} objects, {len(rid)} ids, {dict(log)} | s/frame "
                  + " ".join(f"{k} {v / (t + 1):.3f}" for k, v in tm.items()), flush=True)
    save(run, args.tag, frames, [[] for _ in frames], {"n_instances": len(rid), "objects_created": len(seen),
                                                       "events": dict(log), "params": vars(args),
                                                       "sec_per_frame": {k: v / n_fr for k, v in tm.items()}})
    print(f"{len(seen)} objects, {len(rid)} ids, {dict(log)} | s/frame " + " ".join(f"{k} {v / n_fr:.3f}" for k, v in tm.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_v3")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="op")
    ap.add_argument("--k", type=int, default=8, help="3D points per object (prompt size)")
    ap.add_argument("--min_vis", type=int, default=2, help="visible points needed to query an object")
    ap.add_argument("--tol_rel", type=float, default=0.06, help="depth test tolerance per metre (+5 cm)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--keep_frac", type=float, default=0.5, help="points are refreshed only when fewer than this share is still on the mask")
    ap.add_argument("--min_px", type=int, default=150)
    ap.add_argument("--min_q", type=float, default=0.5)
    ap.add_argument("--veto", type=float, default=0.65)
    ap.add_argument("--dup", type=float, default=0.8, help="IoU / covered share for duplicates")
    ap.add_argument("--cell", type=int, default=16, help="discovery: one point prompt per cell px of uncovered pixels")
    ap.add_argument("--reid", type=float, default=0.8)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--min_conf", type=float, default=0.8)
    ap.add_argument("--bank", type=int, default=16)
    ap.add_argument("--diverse", type=float, default=0.9)
    ap.add_argument("--min_frames", type=int, default=3)
    ap.add_argument("--frames", type=int, default=0)
    main(ap.parse_args())
