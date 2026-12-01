"""Online 4D id matching: per frame, every SAM 3 mask is matched to the object it came from, all at once (Hungarian), with
one score; no static / dynamic state, no leave / pick-up rules. Objects just are where they were last seen.

Object memory: 3D prompt + 3 cm voxel votes (Method A), an appearance bank (mask-pooled SAM 3 tracker features of
up to --bank observations that differ from each other: a new one joins when its cosine to every banked one is
< --diverse; the oldest leaves), and its last centroid and frame. Confidence c = sigmoid(SAM object score) x
predicted IoU.
Score of mask m for object o:
    w_geo * Method A score (prompt share + visible-voxel IoU) / 2-mean
  + w_app * max cosine(m's appearance, o's bank)
  + w_loc * exp(-|centroid_m - last centroid_o| / (r0 + speed * frames since o was seen))
With --llr (calib_llr.py) the score is instead the sum of per-cue log-likelihood ratios (same object vs another),
calibrated once on GT: llr_geo(geo) + llr_app(appearance) + llr_loc(distance / location scale); --new is then the
log prior odds for "new object" (0 = even). --dump writes every scored pair (+ GT) for that calibration.
--geo rp: the visible-voxel IoU is replaced by a reprojection IoU, robust to depth errors along the viewing ray: the
object's 3D points from its last --keep_obs observations are projected into frame t (kept unless a surface lies in
front of them by more than --occ_tol x depth) and the 252-grid cells they hit (+1 cell) are compared with the mask.
Votes: a match scoring >= --new to a confirmed object votes as before (Boyer-Moore: other objects' items can flip);
new or unconfirmed objects and matches below --new vote weakly (they only claim unowned items and support their own),
so one doubtful decision cannot take an object's place over. A mask below --min_conf cannot start an object but may
still match one scoring >= --drop.
Candidates: objects sharing prompts / voxels with m, objects last seen near it (within the location scale x 3) and
the --topk most similar-looking objects. Each mask may instead be a new object (score --new) if c >= --min_conf,
else it is dropped (id 0). One-to-one per frame (scipy linear_sum_assignment). Every matched observation votes.
Output as assoc_dyn.py (sam31/<tag>/merged); an object gets its id when seen in --min_frames frames.
"""

import argparse
import collections
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from assoc_dyn import save
from export_viewer import unproject
from sam_points import load_prompts
from sam_points_assoc import Voxels, Votes

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504


def add_weak(V, items, o):
    """Vote without overriding: support items already o's, claim unowned ones."""
    lab = V.lab[items]
    V.conf[items[lab == o]] += 1
    free = items[lab < 0]
    V.lab[free] = o; V.conf[free] = 1


def reproj(Q, w2c, K, D, valid, tol, g=S // 2):
    """Grid cells (g x g, flat) hit by the visible points of Q, dilated by one cell."""
    Pc = Q @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]
    u = Pc[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]
    v = Pc[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]
    ok = (z > 0.05) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
    ui, vi = u[ok].astype(int), v[ok].astype(int); z = z[ok]
    d = D[vi, ui]
    keep = valid[vi, ui] & (d > 0) & (d >= z * (1 - tol) - 0.05)   # not hidden behind a nearer surface
    gx, gy = (ui[keep] // 2).clip(0, g - 1), (vi[keep] // 2).clip(0, g - 1)
    if not len(gx):
        return np.zeros(0, np.int64)
    cells = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cells.append((gy + dy).clip(0, g - 1) * g + (gx + dx).clip(0, g - 1))
    return np.unique(np.concatenate(cells))


def main(args):
    run = Path(args.output) / args.name
    src = run / "sam_points" / args.src
    vox = Voxels(run, args.voxel)
    n_fr = len(vox.c2w)
    gv, gu = np.mgrid[1:S:2, 1:S:2]
    pxyz, _ = load_prompts(run / "viewer", args.prompts)
    pv, vv = Votes(), Votes()
    seen, rid, frames = [], {}, []
    bank, last_c, last_t = {}, {}, {}
    obj_pts = collections.defaultdict(list)                 # object -> its last --keep_obs observations' points
    log = collections.Counter()
    llr = None
    if args.llr:
        import json
        L = json.load(open(args.llr))
        llr = {k: (np.array(v["x"]), np.array(v["llr"])) for k, v in L.items()}
    dump, dump_as = [], []
    if args.dump:
        import json
        from eval_sam31 import load_gt_mask
        fj = json.load(open(run / "frames/frames.json")); seq = Path(args.dataset) / fj["seq"]
        tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    for t in range(args.frames or n_fr):
        z = np.load(src / f"frame_{t:06d}.npz")
        lab, idx = z["label"], z["idx"]
        R = vox(t, gv, gu)
        zt = np.load(run / f"da3/results_output/frame_{t}.npz")
        X = unproject(zt["depth"], zt["intrinsics"], vox.c2w[t])[gv, gu]
        okp = vox.valid[gv, gu] & (zt["depth"][gv, gu] > 0)
        w2c = np.linalg.inv(vox.c2w[t]); occ = {}
        vv.grow(len(vox.rows)); pv.grow(len(pxyz))
        lg = lab[gv, gu]
        vis = vv.lab[np.unique(R[R >= 0])]
        n_vis = collections.Counter(vis[vis >= 0].tolist())
        uv = z["uv"].astype(int).clip(0, S - 1)
        p_in = lab[uv[:, 1], uv[:, 0]]
        conf = 1 / (1 + np.exp(-z["objscore"].astype(np.float64))) * z["q"] if len(z["label_prompt"]) else []
        feat = z[args.feat].astype(np.float32) if len(z["label_prompt"]) else []
        if args.dump:
            gt = load_gt_mask(seq, tf[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 1)
            gix = (np.arange(S) * gt.shape[0] / S).astype(int); gt = gt[np.ix_(gix, gix)].astype(np.int64)
        ms = []
        for k in range(len(z["label_prompt"])):
            sel = lg == k + 1
            P = X[sel & okp]
            if len(P) < 5:
                continue
            prm = idx[p_in == k + 1]; prm = prm[prm >= 0]
            f = feat[k] / (np.linalg.norm(feat[k]) + 1e-6)
            g_id = -1
            if args.dump:
                u, cnt = np.unique(gt[lab == k + 1], return_counts=True)
                g_id = int(u[cnt.argmax()]) if cnt.max() >= 0.5 * cnt.sum() else -1
            ms.append(dict(k=k + 1, prm=prm, vx=np.unique(R[sel & (R >= 0)]), c=float(conf[k]), f=f,
                           cen=np.median(P, 0), gt=g_id, sel=sel.ravel(), P=P[::max(1, len(P) // 400)]))
        # candidates and scores
        objs = [o for o in bank]
        if objs:
            O = np.array(objs); Cen = np.stack([last_c[o] for o in objs]); dt = t - np.array([last_t[o] for o in objs])
            scale = args.r0 + args.speed * dt
            Fb = np.concatenate([bank[o] for o in objs]); owner = np.repeat(np.arange(len(objs)), [len(bank[o]) for o in objs])
        score = {}
        for i, m in enumerate(ms):
            pl = pv.lab[m["prm"]]; pl = pl[pl >= 0]
            vo = vv.lab[m["vx"]]; vo = vo[vo >= 0]
            share, inter = collections.Counter(pl.tolist()), collections.Counter(vo.tolist())
            cand = set(share) | set(inter)
            if objs:
                app_all = np.full(len(objs), -1.0); np.maximum.at(app_all, owner, Fb @ m["f"])
                cand |= set(O[np.argsort(-app_all)[:args.topk]].tolist())
                near = np.flatnonzero(np.linalg.norm(Cen - m["cen"], axis=1) <= 3 * scale)
                cand |= set(O[near].tolist())
                pos = {o: j for j, o in enumerate(objs)}
            for o in cand:
                if o not in bank:
                    continue
                if args.geo == "rp":
                    if o not in occ:
                        occ[o] = reproj(np.concatenate(obj_pts[o]), w2c, zt["intrinsics"], zt["depth"], vox.valid,
                                        args.occ_tol) if obj_pts[o] else np.zeros(0, np.int64)
                    inter_rp = int(m["sel"][occ[o]].sum())
                    s_v = inter_rp / max(len(occ[o]) + int(m["sel"].sum()) - inter_rp, 1)
                else:
                    s_v = inter[o] / max(len(m["vx"]) + n_vis[o] - inter[o], 1)
                geo = (share[o] / len(pl) + s_v) / 2 if len(pl) else s_v
                j = pos[o]
                dn = float(np.linalg.norm(m["cen"] - Cen[j]) / scale[j])
                if llr:
                    score[i, o] = sum(float(np.interp(v, *llr[k])) for k, v in (("geo", geo), ("app", app_all[j]), ("loc", dn)))
                else:
                    score[i, o] = args.w_geo * geo + args.w_app * float(app_all[j]) + args.w_loc * float(np.exp(-dn))
                if args.dump:
                    dump.append((t, m["gt"], o, geo, float(app_all[j]), dn))
        # one-to-one assignment with a "new object" (or "drop") column per mask
        assign = {}
        if ms:
            cols = sorted({o for (_, o) in score})
            ci = {o: j for j, o in enumerate(cols)}
            nm = len(ms)
            Mx = np.full((nm, len(cols) + nm), -1e6)
            for (i, o), s in score.items():
                Mx[i, ci[o]] = s
            for i in range(nm):
                Mx[i, len(cols) + i] = args.new if ms[i]["c"] >= args.min_conf else args.drop
            r, c = linear_sum_assignment(-Mx)
            for i, j in zip(r, c):
                m = ms[i]
                if j < len(cols) and Mx[i, j] > -1e5:
                    o = cols[j]; log["matched"] += 1
                elif m["c"] >= args.min_conf:
                    o = len(seen); seen.append(0); log["new"] += 1
                else:
                    log["dropped"] += 1
                    if args.dump:
                        dump_as.append((-1, m["gt"], t, 2))
                    continue
                assign[m["k"]] = o
                if args.dump:
                    dump_as.append((o, m["gt"], t, 0 if j < len(cols) else 1))   # matched / new
                if (j < len(cols) and Mx[i, j] >= args.new and o in rid) or j >= len(cols):
                    obj_pts[o] = (obj_pts[o] + [m["P"]])[-args.keep_obs:]
                if j < len(cols) and Mx[i, j] >= args.new and o in rid:
                    pv.add(m["prm"], o); vv.add(m["vx"], o)
                else:
                    add_weak(pv, m["prm"], o); add_weak(vv, m["vx"], o); log["weak vote"] += 1
                seen[o] += 1
                if seen[o] >= args.min_frames and o not in rid:
                    rid[o] = len(rid) + 1
                if o not in bank:
                    bank[o] = m["f"][None]
                elif m["c"] >= args.min_conf and (bank[o] @ m["f"]).max() < args.diverse:
                    bank[o] = np.concatenate([bank[o], m["f"][None]])[-args.bank:]
                last_c[o], last_t[o] = m["cen"], t
        frames.append((lab, {k: rid.get(o, 0) for k, o in assign.items()}))
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}/{n_fr}: {len(seen)} objects, {len(rid)} ids, {dict(log)}", flush=True)
    save(run, args.tag, frames, [[] for _ in frames], {"n_instances": len(rid), "objects_created": len(seen),
                                                       "events": dict(log), "params": vars(args)})
    print(f"{len(seen)} objects, {len(rid)} ids, {dict(log)}", flush=True)
    if args.dump:
        np.savez(args.dump, pairs=np.array(dump, np.float64), assigned=np.array(dump_as, np.int64))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_hold")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="sam_on5_emb", help="sam_points/<src> (sam_points.py --save_emb)")
    ap.add_argument("--prompts", default="on5")
    ap.add_argument("--tag", default="m4d")
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--feat", default="s2", choices=["ptr", "pe", "s2"])
    ap.add_argument("--bank", type=int, default=16)
    ap.add_argument("--diverse", type=float, default=0.9)
    ap.add_argument("--w_geo", type=float, default=1.0)
    ap.add_argument("--w_app", type=float, default=1.0)
    ap.add_argument("--w_loc", type=float, default=0.5)
    ap.add_argument("--new", type=float, default=1.2, help="score of 'this mask is a new object'")
    ap.add_argument("--llr", default=None, help="calibrated per-cue log-likelihood ratios (calib_llr.py)")
    ap.add_argument("--dump", default=None, help="write scored pairs + GT (npz) for calib_llr.py")
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--geo", default="voxel", choices=["voxel", "rp"], help="3D overlap: visible-voxel IoU or reprojection IoU")
    ap.add_argument("--keep_obs", type=int, default=5, help="--geo rp: observations whose points represent the object")
    ap.add_argument("--occ_tol", type=float, default=0.1, help="--geo rp: relative depth tolerance of the occlusion test")
    ap.add_argument("--drop", type=float, default=4.0, help="a mask below --min_conf matches an object scoring >= this, else is dropped")
    ap.add_argument("--min_conf", type=float, default=0.8, help="only masks this confident may start an object")
    ap.add_argument("--r0", type=float, default=0.1, help="location scale for an object seen a frame ago (m)")
    ap.add_argument("--speed", type=float, default=0.05, help="location scale growth per frame unseen (m)")
    ap.add_argument("--topk", type=int, default=5, help="also consider the k most similar-looking objects")
    ap.add_argument("--min_frames", type=int, default=3)
    ap.add_argument("--frames", type=int, default=0)
    main(ap.parse_args())
