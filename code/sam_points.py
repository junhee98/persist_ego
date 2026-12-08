"""Per-frame SAM 3 masks from the 3D point prompts (prompt_sample.py).

Per frame t (online: only prompts first observed at frames <= t):
  1 visible prompts  project every chunk's prompts with the GT pose; keep those inside the image whose depth agrees with
                     DA3 depth (occlusion test); drop near-duplicates from overlapping chunks (< --dedup m apart)
  2 SAM              SAM 3 image model, point-prompt task (one image encoding, all points batched): per point 3 candidate
                     masks with predicted IoU and stability (area at logit > +1 / area at logit > -1)
  3 selection        per point the candidate with the best predicted IoU among those with stability >= --min_stab;
                     dropped if that IoU < --min_iou; then mask NMS (IoU >= --nms) keeping the higher predicted IoU
  4 label map        kept masks painted big first, smaller on top (one mask per pixel)
Writes output/<name>/sam_points/<tag>/frame_%06d.npz: label (504 x 504, 0 = none), idx / uv (visible prompts and their
pixels), kept (prompts whose mask was kept), label_prompt (label k+1 came from visible prompt label_prompt[k]).
sam_points_assoc.py links the masks into 3D objects.
With --change (change_detect.py): static prompts landing on appeared pixels are dropped and appeared regions get
dynamic 2D prompts (idx -1, never stored in 3D); prompts that prompt_online.py --change killed (death.npy) are skipped.
--save_cands also writes every prompt's 3 candidates (frame_%06d_cands.pkl.gz).
Speed (default): the mask decoder is torch.compiled (--compile; point batches padded to --batch 256), and without
--save_cands the best candidate, its selection and the NMS stay on the GPU (only kept masks come back): ~0.9 s/frame vs
1.7 (same masks up to bf16 noise: ~95 % of regions IoU >= 0.9).
--greedy K: coverage-greedy SAM instead of all prompts at once (greedy_masks): rounds of K prompts spread farthest-first over
the prompts no kept mask covers yet, then refining rounds inside the kept masks until --patience rounds add nothing;
idx / uv still list every visible prompt (the linking's prompt votes), n_sam the prompts run.
--online SPACING (one shard; with or without --greedy): prompts are made here frame by frame (prompt_online.OnlinePrompts) only on
pixels none of the frame's masks covers, get their masks in the same frame, and are written to viewer/prompts/<prompts>.
"""

import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

PERSIST_EGO = Path(__file__).resolve().parents[1]
from export_viewer import S


def load_prompts(V, tag):
    """All chunks' 3D prompts and the frame each was first observed in."""
    pm = json.load(open(V / "prompts" / tag / "meta.json"))
    owned = {c["id"]: c["owned"][0] for c in json.load(open(V / "meta.json"))["chunks"]}
    xyz, first = [], []
    for c in pm["chunks"]:
        a = np.fromfile(V / "prompts" / tag / f"chunk_{c['id']:02d}.xyz", np.float32).reshape(-1, 3)
        xyz.append(a); first.append(owned[c["id"]] + np.searchsorted(np.asarray(c["counts"]), np.arange(len(a)), side="right"))
    return np.concatenate(xyz), np.concatenate(first)


def visible(xyz, first, t, z, c2w, dedup, death=None, cell=0):
    """Indices of prompts seen by frame t (online, alive, in image, depth-consistent), and their pixel coords (504)."""
    D, K = z["depth"], z["intrinsics"]
    cand = np.flatnonzero((first <= t) & (death > t if death is not None else True))
    w2c = np.linalg.inv(c2w)
    pc = xyz[cand] @ w2c[:3, :3].T + w2c[:3, 3]
    Z = pc[:, 2]
    u, v = pc[:, 0] / np.maximum(Z, 1e-6) * K[0, 0] + K[0, 2], pc[:, 1] / np.maximum(Z, 1e-6) * K[1, 1] + K[1, 2]
    H, W = D.shape
    ok = (Z > 0.05) & (u >= 0) & (v >= 0) & (u < W) & (v < H)
    d = np.where(ok, D[np.clip(v, 0, H - 1).astype(int), np.clip(u, 0, W - 1).astype(int)], 0)
    ok &= (d > 0) & (np.abs(Z - d) < 0.05 * d + 0.05)
    idx, uv, P = cand[ok], np.stack([u[ok], v[ok]], 1), xyz[cand[ok]]
    keep = []                                            # greedy 3D dedup across overlapping chunks (0 = off: online
    for i in np.argsort(first[idx], kind="stable") if dedup else []:   # prompts are already spaced)
        if not keep or np.min(np.linalg.norm(P[keep] - P[i], axis=1)) >= dedup:
            keep.append(i)
    keep = np.array(sorted(keep), int) if dedup else np.arange(len(idx))
    if cell:                                             # at most one prompt per cell x cell px (the oldest): far
        c = (uv[keep] // cell).astype(np.int64)          # surfaces would otherwise pack many prompts into few pixels
        o = np.argsort(first[idx[keep]], kind="stable")
        _, f = np.unique(c[o, 0] * 10000 + c[o, 1], return_index=True)
        keep = np.sort(keep[o[f]])
    return idx[keep], uv[keep]


class Sam:
    def __init__(self, device):
        import sam3
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        bpe = str(Path(sam3.__file__).parent / "assets/bpe_simple_vocab_16e6.txt.gz")
        self.model = build_sam3_image_model(bpe_path=bpe, enable_inst_interactivity=True, device=device)
        self.proc = Sam3Processor(self.model)
        self.pad = 0                                      # pad point batches to this size (fixed shapes for compile)
        self.box = None                                   # crop box in the full frame (--full_frames)

    def compile(self, batch):
        """torch.compile the mask decoder (~2x faster); batches are padded to `batch` so it compiles once."""
        pred = self.model.inst_interactive_predictor
        pred.model.sam_mask_decoder = torch.compile(pred.model.sam_mask_decoder)
        self.pad = batch

    @torch.no_grad()
    def set(self, img):
        """Encode the image once; features as in Sam3Image.predict_inst."""
        pred = self.model.inst_interactive_predictor
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.proc.set_image(img)
            _, feats, _, _ = pred.model._prepare_backbone_features(state["backbone_out"]["sam2_backbone_out"])
            feats[-1] = feats[-1] + pred.model.no_mem_embed
            feats = [f.permute(1, 2, 0).view(1, -1, *fs) for f, fs in zip(feats[::-1], pred._bb_feat_sizes[::-1])][::-1]
        pred._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
        pred._is_image_set, pred._orig_hw = True, [(state["original_height"], state["original_width"])]
        self.maps = {"pe": state["backbone_out"]["vision_features"][0],                 # [256, 72, 72] SAM 3 detector
                     "s2": state["backbone_out"]["sam2_backbone_out"]["vision_features"][0]}   # tracker branch
        if self.box is not None:                         # full frame encoded: the crop's part of the maps, same grid
            W = img.size[0]; a, b = self.box[0] / W * 2 - 1, self.box[2] / W * 2 - 1
            g = torch.linspace(0, 1, 72, device=self.maps["s2"].device) * (b - a) + a
            grid = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1)[None]
            self.maps = {k: torch.nn.functional.grid_sample(f[None].float(), grid, align_corners=False)[0].to(f.dtype) for k, f in self.maps.items()}

    def clear(self):
        pred = self.model.inst_interactive_predictor
        pred._features, pred._is_image_set = None, False

    @torch.no_grad()
    def predict(self, p, ix, best=None):
        """(masks at rows / cols ix, predicted IoU, stability) of points p, 3 candidates each. Same as predict_inst, but
        the full-resolution masks stay on the GPU and only the ix-subsampled ones come back.
        best=min_stab: per point only the candidate with the best predicted IoU among those with stability >= min_stab
        (-1 if none), as GPU tensors (masks [n, h, w], predicted IoU [n])."""
        pred = self.model.inst_interactive_predictor
        ixt = torch.as_tensor(ix, device=pred.device)
        n = len(p)
        if self.pad and n < self.pad:                    # repeat the last point: one shape, one compilation
            p = np.concatenate([p, np.repeat(p[-1:], self.pad - n, 0)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mi, uc, lb, ub = pred._prep_prompts(p[:, None, :], np.ones((len(p), 1)), None, None, True)
            # = pred._predict(uc, lb, ub, mi, True), keeping the mask tokens and object scores
            se, de = pred.model.sam_prompt_encoder(points=(uc, lb), boxes=None, masks=None)
            lo, q, tok, osc = pred.model.sam_mask_decoder(
                image_embeddings=pred._features["image_embed"][-1].unsqueeze(0),
                image_pe=pred.model.sam_prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=se,
                dense_prompt_embeddings=de, multimask_output=True, repeat_image=len(p) > 1,
                high_res_features=[f[-1].unsqueeze(0) for f in pred._features["high_res_feats"]])
            lo, q, tok, osc = lo[:n], q[:n], tok[:n], osc[:n]
            lof = lo.float()
            stab = (lof > 1).sum((2, 3)) / (lof > -1).sum((2, 3)).clamp(min=1)
            if best is not None:                         # choose on the low-res logits, upsample only the chosen mask
                q = torch.where(stab.double() >= best, q.float(), torch.full_like(q.float(), -1))
                b = q.argmax(1); r = torch.arange(n, device=q.device)
                self.last_ptr = pred.model.obj_ptr_proj(tok[r, b]).float()   # SAM's object pointer (tracker memory)
                self.last_score = osc[:, 0].float()                         # object score logit (> 0: object present)
                m = pred._transforms.postprocess_masks(lo[r, b][:, None], pred._orig_hw[-1])[:, 0] > pred.mask_threshold
                return m[:, ixt][:, :, ixt], q[r, b]
            m = pred._transforms.postprocess_masks(lo, pred._orig_hw[-1]) > pred.mask_threshold
            return m[:, :, ixt][:, :, :, ixt].cpu().numpy(), q.float().cpu().numpy(), stab.double().cpu().numpy()

    def __call__(self, img, pts, batch, ix):
        """Yields predict() per batch of points."""
        self.set(img)
        try:
            for b in range(0, len(pts), batch):
                yield self.predict(pts[b:b + batch], ix)
        finally:
            self.clear()


def dynamic_points(app, args):
    """Prompts for appeared regions (252 grid): per component of >= --dyn_min px, up to --dyn_max points at maxima of the
    distance to the region border (each suppresses a disc of its own radius). Returns pixel coords at 504."""
    lab, n = ndimage.label(app)
    pts = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < args.dyn_min:
            continue
        dt = ndimage.distance_transform_edt(m)
        for _ in range(args.dyn_max):
            r, c = np.unravel_index(dt.argmax(), dt.shape)
            if dt[r, c] < 2:
                break
            pts.append((2 * c + 1, 2 * r + 1))
            yy, xx = np.ogrid[:dt.shape[0], :dt.shape[1]]
            dt[(yy - r) ** 2 + (xx - c) ** 2 <= max(dt[r, c], 4) ** 2] = 0
    return np.array(pts, np.float64).reshape(-1, 2)


def fps2d(uv, k, first=()):
    """k indices of uv spread farthest-first (starting with the indices in first)."""
    sel = list(first)[:k]
    d = np.full(len(uv), np.inf)
    for i in sel:
        d = np.minimum(d, ((uv - uv[i]) ** 2).sum(1))
    if not sel:
        sel = [0]; d = ((uv - uv[0]) ** 2).sum(1)
    while len(sel) < min(k, len(uv)):
        i = int(d.argmax()); sel.append(i); d = np.minimum(d, ((uv - uv[i]) ** 2).sum(1))
    return np.array(sel, int)


def greedy_masks(sam, img, uv, dyn, args, ix, scale, cover=None, k=None):
    """Coverage-greedy SAM: rounds of --greedy prompts spread farthest-first over the prompts no kept mask covers yet
    (dynamic ones first); a kept mask (best candidate, predicted IoU >= --min_iou, IoU < --nms with every kept mask)
    covers its pixels. Once everything is covered, rounds over covered, untried prompts look for smaller objects
    inside the kept masks until --patience rounds in a row add no mask. Returns (kept prompt indices, their masks, SAM prompts run)."""
    n = len(uv)
    tried = np.zeros(n, bool)
    cover = np.zeros((S, S), bool) if cover is None else cover
    kept, masks, small, kq, n_sam, empty = [], [], [], [], 0, 0
    px = uv.astype(int).clip(0, S - 1)
    while True:
        unc = ~tried & ~cover[px[:, 1], px[:, 0]]
        refine = not unc.any()
        pool = np.flatnonzero(unc if not refine else ~tried)
        if not len(pool):
            break
        k = k or args.greedy
        pick = pool if k >= len(pool) else pool[fps2d(uv[pool], k, np.flatnonzero(dyn[pool]))]
        M, Q, stab = (np.concatenate(x) for x in zip(*[sam.predict(uv[pick[b:b + args.batch]] * scale, ix)
                                                       for b in range(0, len(pick), args.batch)]))
        tried[pick] = True; n_sam += len(pick)
        q = np.where(stab >= args.min_stab, Q, -1)
        best = q.argmax(1); r = np.arange(len(pick))
        q, M = q[r, best], M[r, best]
        added = 0
        for j in np.argsort(-q):
            if q[j] < args.min_iou or not M[j].any():
                continue
            sm = M[j][::4, ::4].ravel().astype(np.float32)
            if small:
                Sm = np.stack(small); inter = Sm @ sm
                dup = np.flatnonzero(inter / np.maximum(Sm.sum(1) + sm.sum() - inter, 1) >= args.nms)
                if len(dup):                             # a duplicate: the higher predicted IoU wins (as in the NMS)
                    b = dup[np.argmax(np.array(kq)[dup])]
                    if args.replace and q[j] > kq[b]:
                        kept[b], masks[b], small[b], kq[b] = pick[j], M[j], sm, q[j]; cover |= M[j]
                    continue
            kept.append(pick[j]); masks.append(M[j]); small.append(sm); kq.append(q[j]); cover |= M[j]; added += 1
        empty = empty + 1 if refine and not added else 0
        if empty >= args.patience:
            break
    return np.array(kept, int), masks, n_sam


def gray(ctx, t):
    import cv2
    return cv2.resize(cv2.imread(str(ctx["run"] / f"frames/{t:06d}.jpg"), cv2.IMREAD_GRAYSCALE), (S, S), interpolation=cv2.INTER_AREA)


def flow_carry(ctx, t):
    """The last frame's label map carried to frame t by optical flow (DIS, backward: where each pixel was)."""
    import cv2
    if "dis" not in ctx:
        ctx["dis"] = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fl = ctx["dis"].calc(gray(ctx, t), ctx["prev"][0], None)
    yy, xx = np.mgrid[0:S, 0:S]
    pu = np.round(xx + fl[..., 0]).astype(int); pq = np.round(yy + fl[..., 1]).astype(int)
    inside = (pu >= 0) & (pu < S) & (pq >= 0) & (pq < S)
    return np.where(inside, ctx["prev"][1][pq.clip(0, S - 1), pu.clip(0, S - 1)], 0)


def frame_image(ctx, t):
    """The frame SAM encodes: the run's frame, or with --full_frames the uncropped frame (full_frames/, crop box in it)."""
    return Image.open(ctx["run"] / ("full_frames" if ctx.get("box") else "frames") / f"{t:06d}.jpg").convert("RGB")


def process_frame(sam, ctx, t, args):
    z = np.load(ctx["run"] / f"da3/results_output/frame_{t}.npz")
    encoded = False
    if args.online_feat:                                 # encode, then this frame's feature-aware prompts, then decode
        img0 = frame_image(ctx, t)
        sam.set(img0); encoded = True
        M = torch.nn.functional.avg_pool2d(sam.maps["s2"].float()[None], 2)[0].cpu().numpy()
        ctx["op"].step(t, z, maps=M)
        ctx["xyz"], ctx["first"], ctx["death"] = ctx["op"].pts, np.array(ctx["op"].first), ctx["op"].death
    idx, uv = visible(ctx["xyz"], ctx["first"], t, z, ctx["c2w"][t], args.dedup, ctx.get("death"), args.cell)
    if args.change:                                      # static prompts off appeared pixels, dynamic prompts on them
        app = np.load(ctx["run"] / "change" / args.change / f"frame_{t:06d}.npz")["appeared"]
        on = ndimage.binary_dilation(app, iterations=2)[(uv[:, 1] // 2).astype(int).clip(0, S // 2 - 1), (uv[:, 0] // 2).astype(int).clip(0, S // 2 - 1)]
        idx, uv = idx[~on], uv[~on]
        dyn = dynamic_points(app, args)
        idx, uv = np.concatenate([idx, np.full(len(dyn), -1, idx.dtype)]), np.concatenate([uv, dyn]) if len(dyn) else uv
    if args.flow_prompts and ctx.get("prev") is not None:   # the last frame's masks carried here by optical flow: one
        W = flow_carry(ctx, t)                           #   with no prompt on it now (a moving object: the 3D prompts
        hit = np.unique(W[uv[:, 1].astype(int).clip(0, S - 1), uv[:, 0].astype(int).clip(0, S - 1)]) if len(uv) else []
        bare = (W > 0) & ~np.isin(W, hit)                #   stay where they were) gets 2D prompts (idx -1)
        dyn = dynamic_points(bare[1::2, 1::2], args)
        if len(dyn):
            idx, uv = np.concatenate([idx, np.full(len(dyn), -1, idx.dtype)]), np.concatenate([uv, dyn]) if len(uv) else dyn
    img = frame_image(ctx, t)
    out = {"label": np.zeros((S, S), np.uint16), "idx": idx, "uv": uv, "kept": np.zeros(len(idx), bool)}
    if not len(idx) and ("op" not in ctx or args.online_feat):
        if encoded:
            sam.clear()
        return out
    side, off = (ctx["box"][2] - ctx["box"][0], ctx["box"][0]) if ctx.get("box") else (img.size[0], 0)
    ix = (off + (np.arange(S) + 0.5) * side / S).astype(int)
    if args.greedy or ("op" in ctx and not args.online_feat):   # (--online without --greedy: one round of all prompts, i.e.
        K = args.greedy or 10 ** 9                       #  the plain NMS, then this frame's new prompts the same way)
        sam.set(img)
        try:
            kept, ms, out["n_sam"] = (greedy_masks(sam, img, uv, idx < 0, args, ix, img.size[0] / z["depth"].shape[1], k=K)
                                      if len(uv) else (np.zeros(0, int), [], 0))
            if "op" in ctx:                              # online prompts: new ones only on pixels no mask covers
                cov = np.zeros((S, S), bool)
                for mk in ms:
                    cov |= mk
                n0 = len(ctx["op"].pts)
                ctx["op"].step(t, z, ~cov)
                ctx["xyz"], ctx["first"], ctx["death"] = ctx["op"].pts, np.array(ctx["op"].first), ctx["op"].death
                if len(ctx["op"].pts) > n0:              # this frame's new prompts get their masks now
                    nidx, nuv = visible(ctx["xyz"][n0:], ctx["first"][n0:], t, z, ctx["c2w"][t], 0, None, args.cell)
                    if len(nidx):
                        k2, ms2, n2 = greedy_masks(sam, img, nuv, np.zeros(len(nidx), bool), args, ix,
                                                   img.size[0] / z["depth"].shape[1], cov, k=K)
                        kept = np.r_[kept, k2 + len(idx)]; ms += ms2; out["n_sam"] += n2
                        idx, uv = np.r_[idx, nidx + n0], np.r_[uv, nuv]
                        out.update(idx=idx, uv=uv, kept=np.zeros(len(idx), bool))
        finally:
            sam.clear()
        out["kept"][kept] = True
        order = sorted(range(len(kept)), key=lambda j: -ms[j].sum())   # big first, smaller on top
        for k, j in enumerate(order):
            out["label"][ms[j]] = k + 1
        out["label_prompt"] = kept[order].astype(np.int64) if len(kept) else np.zeros(0, np.int64)
        return out
    if not args.save_cands:                              # selection + NMS on the GPU; only kept masks come back
        sc = side / z["depth"].shape[1]
        if not encoded:
            sam.set(img)
        try:
            mq = []
            for b in range(0, len(uv), args.batch):
                mq.append(sam.predict(uv[b:b + args.batch] * sc + off, ix, best=args.min_stab) + (sam.last_ptr, sam.last_score))
        finally:
            sam.clear()
        m, q = torch.cat([x[0] for x in mq]), torch.cat([x[1] for x in mq])
        ptr, osc = torch.cat([x[2] for x in mq]), torch.cat([x[3] for x in mq])
        area = m.sum((1, 2))
        order = torch.nonzero((q >= args.min_iou) & (area > 0)).flatten()
        order = order[torch.argsort(-q[order], stable=True)]
        kept = []
        if len(order):
            small = m[order][:, ::4, ::4].reshape(len(order), -1).float()
            inter = small @ small.T; a = small.sum(1)
            dup = (inter / torch.clamp(a[:, None] + a[None] - inter, min=1) >= args.nms).cpu().numpy()
            for i in range(len(order)):
                if not dup[i, kept].any():
                    kept.append(i)
        kept = order[kept]
        kept = kept[torch.argsort(-area[kept], stable=True)]           # big first, smaller on top
        if args.save_emb:                                # per kept mask: object pointer, object score, mask-pooled
            w = torch.nn.functional.adaptive_avg_pool2d(m[kept].float()[None], 72)[0].flatten(1)   # features
            w = w / w.sum(1, keepdim=True).clamp(min=1e-6)
            out.update(ptr=ptr[kept].cpu().numpy().astype(np.float16), objscore=osc[kept].cpu().numpy(),
                       q=q[kept].cpu().numpy(), **{k: (w @ f.float().flatten(1).T).float().cpu().numpy().astype(np.float16)
                                                     for k, f in sam.maps.items()})
            out["maps"] = {k: torch.nn.functional.avg_pool2d(f.float()[None], 2)[0].cpu().numpy().astype(np.float16)
                           for k, f in sam.maps.items()}             # [256, 36, 36] per frame (3D feature lifting)
        km = m[kept].cpu().numpy(); kept = kept.cpu().numpy()
        out["kept"][kept] = True
        for k in range(len(kept)):
            out["label"][km[k]] = k + 1
        out["label_prompt"] = kept.astype(np.int64)
        return out
    q_all, masks = [], []
    cands = Cands() if args.save_cands else None
    for M, Q, stab in sam(img, uv * img.size[0] / z["depth"].shape[1], args.batch, ix):   # one candidate per point
        q = np.where(stab >= args.min_stab, Q, -1)
        best = q.argmax(1); r = np.arange(len(best))
        q_all.append(q[r, best]); masks.append(M[r, best])
        if cands:
            cands.add(M, Q, stab)
    q, m = np.concatenate(q_all), np.concatenate(masks)
    order = np.flatnonzero((q >= args.min_iou) & (m.sum((1, 2)) > 0))
    order = order[np.argsort(-q[order])]
    kept = []                                            # mask NMS on 4x-subsampled masks
    if len(order):
        small = m[order][:, ::4, ::4].reshape(len(order), -1).astype(np.float32)
        inter = small @ small.T; area = small.sum(1)
        dup = inter / np.maximum(area[:, None] + area[None] - inter, 1) >= args.nms
        for a in range(len(order)):
            if not any(dup[a, b] for b in kept):
                kept.append(a)
    kept = order[kept]
    out["kept"][kept] = True
    for k, i in enumerate(sorted(kept, key=lambda i: -m[i].sum())):     # big first, smaller on top
        out["label"][m[i]] = k + 1
    out["label_prompt"] = np.array(sorted(kept, key=lambda i: -m[i].sum()), np.int64)   # label k+1 <- visible prompt
    if cands:
        out["cands"] = cands.result()
    return out


class Cands:
    """All 3 SAM candidates of every prompt, deduplicated within the frame (IoU >= 0.9 at 1/4 resolution):
    rle (unique masks, 504 px), map [n_prompts, 3] -> index into rle (-1 = empty), q / stab [n_prompts, 3]."""
    def __init__(self):
        self.small, self.area, self.rle, self.map, self.q, self.stab = None, None, [], [], [], []

    def add(self, M, Q, stab):
        from pycocotools import mask as mask_utils
        B = M.shape[0]
        flat = M.reshape(B * 3, S, S)
        sm = torch.from_numpy(np.ascontiguousarray(flat[:, ::4, ::4]).reshape(B * 3, -1)).cuda().float()
        a = sm.sum(1)
        idx = np.full(B * 3, -1, np.int64)
        best_iou, best = torch.zeros(B * 3, device="cuda"), torch.zeros(B * 3, dtype=torch.long, device="cuda")
        if self.small is not None:                       # against the frame's unique masks so far
            inter = sm @ self.small.T
            iou = inter / (a[:, None] + self.area[None] - inter).clamp(min=1)
            best_iou, best = iou.max(1)
        inter_b = sm @ sm.T
        iou_b = (inter_b / (a[:, None] + a[None] - inter_b).clamp(min=1)).cpu().numpy()
        best_iou, best, a_np = best_iou.cpu().numpy(), best.cpu().numpy(), a.cpu().numpy()
        new = []
        for j in range(B * 3):
            if a_np[j] == 0:
                continue
            if best_iou[j] >= 0.9:
                idx[j] = best[j]; continue
            dup = [i for i in new if iou_b[j, i] >= 0.9]
            if dup:
                idx[j] = idx[dup[0]]; continue
            idx[j] = len(self.rle) + len(new); new.append(j)
        for j in new:
            self.rle.append(mask_utils.encode(np.asfortranarray(flat[j].astype(np.uint8))))
        if new:
            self.small = sm[new] if self.small is None else torch.cat([self.small, sm[new]])
            self.area = a[new] if self.area is None else torch.cat([self.area, a[new]])
        self.map.append(idx.reshape(B, 3)); self.q.append(np.asarray(Q, np.float32)); self.stab.append(stab.astype(np.float32))

    def result(self):
        return {"rle": self.rle, "map": np.concatenate(self.map), "q": np.concatenate(self.q), "stab": np.concatenate(self.stab)}


def main(args):
    run = Path(args.output) / args.name
    ctx = {"run": run, "c2w": np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)}
    from export_viewer import load_valid_mask
    ctx["valid"] = load_valid_mask(run / "valid_mask.png", S, S)
    if args.online:                                      # prompts made here, online, where no mask covers (needs --greedy)
        from prompt_online import OnlinePrompts
        assert args.nshards == 1
        ctx["op"] = OnlinePrompts(run, args.online, args.change, args.kill, None, "s2", args.lam, args.cand_voxel,
                                  args.carve, args.carve_rel, args.prompt_conf)
        ctx["xyz"], ctx["first"], ctx["death"] = np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, np.int64)
    else:
        ctx["xyz"], ctx["first"] = load_prompts(run / "viewer", args.prompts)
    if not args.online and (run / "viewer/prompts" / args.prompts / "death.npy").exists():   # prompt_online.py --change: dead prompts skipped
        ctx["death"] = np.load(run / "viewer/prompts" / args.prompts / "death.npy")
    out = run / "sam_points" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    sam = Sam("cuda")
    if args.full_frames:                                 # SAM sees the uncropped frame; prompts, masks, maps stay in the crop
        assert not (args.greedy or args.save_cands)
        ctx["box"] = sam.box = json.load(open(run / "frames/frames.json"))["crop_box"]
    if args.compile:
        sam.compile(args.batch)
    for t in range(args.shard, len(ctx["c2w"]), args.nshards):
        r = process_frame(sam, ctx, t, args)
        r["label"][~ctx["valid"]] = 0                    # no image there (EgoLifter's valid-pixel mask): no mask
        if args.flow_prompts:
            ctx["prev"] = (gray(ctx, t), r["label"])
        if "maps" in r:
            np.savez(out / f"frame_{t:06d}_maps.npz", **r.pop("maps"))
        if "cands" in r:
            with gzip.open(out / f"frame_{t:06d}_cands.pkl.gz", "wb") as fh:
                pickle.dump(r.pop("cands"), fh)
        np.savez_compressed(out / f"frame_{t:06d}.npz", **r)
        if t % 50 < args.nshards:
            print(f"shard {args.shard}: frame {t}: {len(r['idx'])} prompts visible, {r.get('n_sam', len(r['idx']))} to SAM, "
                  f"{r['kept'].sum()} masks kept" + (f", {len(ctx['op'].pts)} prompts" if "op" in ctx else ""), flush=True)
    if "op" in ctx:
        ctx["op"].save(args.prompts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--prompts", default="fps10cm", help="viewer/prompts/<tag> from prompt_sample.py")
    ap.add_argument("--tag", default="sam_fps10cm")
    ap.add_argument("--dedup", type=float, default=0.05, help="drop visible prompts closer than this to an earlier one (m)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--compile", type=int, default=1, help="torch.compile the mask decoder (batches padded to --batch)")
    ap.add_argument("--cell", type=int, default=0, help="at most one prompt per cell x cell px, the oldest (0 = off)")
    ap.add_argument("--min_stab", type=float, default=0.6)
    ap.add_argument("--min_iou", type=float, default=0.7)
    ap.add_argument("--nms", type=float, default=0.8)
    ap.add_argument("--shard", type=int, default=0, help="process frames t % nshards == shard (parallel runs)")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--change", default=None, help="change_detect.py tag: no static prompts on appeared pixels; dynamic prompts there (idx -1)")
    ap.add_argument("--dyn_min", type=int, default=30, help="--change: min appeared component (252 grid px)")
    ap.add_argument("--dyn_max", type=int, default=4, help="--change: max dynamic prompts per component")
    ap.add_argument("--flow_prompts", action="store_true", help="2D prompts (idx -1, --dyn_min / --dyn_max) on the last frame's masks carried by optical flow that no prompt lands on now (moving objects)")
    ap.add_argument("--greedy", type=int, default=0, help="coverage-greedy SAM rounds of this many prompts (0 = all prompts at once)")
    ap.add_argument("--replace", type=int, default=1, help="--greedy: a duplicate with higher predicted IoU replaces the kept mask")
    ap.add_argument("--patience", type=int, default=1, help="--greedy: stop after this many refining rounds adding no mask")
    ap.add_argument("--online", type=float, default=0, help="make online prompts here at this spacing (m), only on pixels no mask covers; written to viewer/prompts/<prompts>")
    ap.add_argument("--kill", type=int, default=2, help="--online --change / --carve: frames seen through before a prompt dies")
    ap.add_argument("--online_feat", action="store_true", help="with --online SPACING: feature-aware prompts from this frame's SAM features, made before decoding it")
    ap.add_argument("--lam", type=float, default=0.25)
    ap.add_argument("--cand_voxel", type=float, default=0.025)
    ap.add_argument("--carve", action="store_true", help="--online: prompts seen through in --kill frames die")
    ap.add_argument("--carve_rel", type=float, default=0.06)
    ap.add_argument("--prompt_conf", type=float, default=None, help="--online: confidence filter coefficient for new prompts (default: the viewer cloud's; 0 = every pixel with depth, e.g. moving objects DA3 is unsure of)")
    ap.add_argument("--save_emb", action="store_true", help="per kept mask: object pointer (ptr), object score, mask-pooled SAM features (pe, s2); per frame feature maps (frame_%%06d_maps.npz)")
    ap.add_argument("--full_frames", action="store_true", help="encode <run>/full_frames (uncropped) instead of the crop frames")
    ap.add_argument("--save_cands", action="store_true", help="also save all 3 candidates of every prompt (frame_%%06d_cands.pkl.gz)")
    main(ap.parse_args())
