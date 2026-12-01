"""Online linking of the per-frame SAM 3 masks (sam_points.py) into 3D objects.

State, built from past frames only:
  prompt votes  per 3D prompt: the object it belongs to (streaming majority vote)
  voxel votes   per 3 cm voxel: the object it belongs to (streaming majority vote); voxels are added as frames reveal them
Per frame t, for every mask of the frame's label map:
  1 evidence    its prompts = the visible prompts whose pixel lies in it; its voxels = the voxels its pixels fall in
                (DA3 depth + pose, every 2nd pixel)
  2 score       per candidate object o: mean of
                  prompt share  share of the mask's already-assigned prompts that belong to o
                  voxel IoU     IoU between the mask's voxels and o's voxels visible in this frame
                (voxel IoU alone when none of its prompts is assigned yet)
  3 match       one-to-one, best score first, score >= --min_score; otherwise a new object
  4 update      the mask's prompts and voxels vote for its object
  5 output      an object gets its id when it is seen for the --min_frames-th time (candidate until then, no id); frame
                t's id map uses the ids known at t and is never revised
Writes sam31/<tag>/merged (per-frame id maps at 910 px,
tracks.json, merged.pkl.gz) and the viewer's 3D instance cloud (export_inst3d.py).
"""

import argparse
import collections
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from pycocotools import mask as mask_utils

from export_inst3d import export_inst3d
from export_viewer import load_valid_mask, unproject

PERSIST_EGO = Path(__file__).resolve().parents[1]


class Votes:
    """Streaming majority vote per item (Boyer-Moore): label + confidence; grows with the item count."""
    def __init__(self):
        self.lab, self.conf = np.zeros(0, np.int64), np.zeros(0, np.int32)

    def grow(self, n):
        if n > len(self.lab):
            self.lab = np.concatenate([self.lab, np.full(n - len(self.lab), -1, np.int64)])
            self.conf = np.concatenate([self.conf, np.zeros(n - len(self.conf), np.int32)])

    def add(self, items, o):
        same = self.lab[items] == o
        self.conf[items[same]] += 1
        other = items[~same]
        self.conf[other] -= 1
        flip = other[self.conf[other] < 0]
        self.lab[flip] = o; self.conf[flip] = 1


class Voxels:
    """3 cm voxel of each sampled pixel of a frame, as a row index; rows are added as new voxels appear (online)."""
    def __init__(self, run, size):
        self.run, self.size, self.n_rows = run, size, 0
        self.c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
        self.valid = load_valid_mask(run / "valid_mask.png", 504, 504)

    @property
    def rows(self):                                      # len(vox.rows) = number of voxels seen so far
        return range(self.n_rows)

    def __call__(self, t, v, u):
        z = np.load(self.run / f"da3/results_output/frame_{t}.npz")
        D = z["depth"]
        ok = (self.valid & (D > 0))[v, u].ravel()
        xyz = unproject(D, z["intrinsics"], self.c2w[t])[v, u].reshape(-1, 3).astype(np.float64)
        ijk = np.floor(xyz[ok] / self.size).astype(np.int64) + (1 << 20)
        keys, inv = np.unique((ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2], return_inverse=True)
        self.xyz, self.ok = xyz.reshape(*v.shape, 3), ok.reshape(v.shape)   # this frame's points (--recent3d)
        # rows: new voxels get the next row numbers in key order (numpy lookup in a sorted key table instead of a dict)
        if not hasattr(self, "_k"):
            self._k, self._r = np.zeros(0, np.int64), np.zeros(0, np.int64)
        j = np.searchsorted(self._k, keys)
        known = (j < len(self._k)) & (self._k[j.clip(0, max(len(self._k) - 1, 0))] == keys) if len(self._k) else np.zeros(len(keys), bool)
        rows = np.empty(len(keys), np.int64)
        rows[known] = self._r[j[known]]
        new = keys[~known]
        n0 = self.n_rows
        rows[~known] = n0 + np.arange(len(new))
        if len(new):
            pos = np.searchsorted(self._k, new)
            self._k = np.insert(self._k, pos, new); self._r = np.insert(self._r, pos, rows[~known])
        self.n_rows = n0 + len(new)
        R = np.full(v.size, -1, np.int64)
        R[ok] = rows[inv.ravel()]
        return R.reshape(v.shape)


def main(args):
    run = Path(args.output) / args.name
    src = run / "sam_points" / args.src
    vox = Voxels(run, args.voxel)
    n_fr = len(vox.c2w)
    gv, gu = np.mgrid[args.stride // 2:504:args.stride, args.stride // 2:504:args.stride]
    pv, vv = Votes(), Votes()
    seen = []                                              # frames per object
    rid = {}                                               # confirmed object -> output id
    frames = []                                            # per frame: (label map, output id per mask)
    last = {}                                              # object -> (frame, its mask then) for --recent
    last3 = {}                                             # object -> (frame, points, KD-tree, box) for --recent3d
    moving = {}                                            # object -> frames in a row seen off its own voxels
    for t in range(n_fr):
        z = np.load(src / f"frame_{t:06d}.npz")
        lab = z["label"]
        R = vox(t, gv, gu)
        vv.grow(len(vox.rows)); pv.grow(int(z["idx"].max()) + 1 if len(z["idx"]) else 0)
        lg = lab[gv, gu]
        R_vis = np.unique(R[R >= 0])
        vis = vv.lab[R_vis]
        n_vis = collections.Counter(vis[vis >= 0].tolist())   # visible voxels per object
        uv = z["uv"].astype(int).clip(0, 503)
        p_in = lab[uv[:, 1], uv[:, 0]]                     # mask each visible prompt lies in (0 = none)
        cands, info = [], {}
        for k in np.unique(lab[lab > 0]).tolist():
            prm, vx = z["idx"][p_in == k], np.unique(R[(lg == k) & (R >= 0)])
            prm = prm[prm >= 0]                            # dynamic 2D prompts (sam_points.py --change) have no 3D id
            info[k] = (prm, vx)
            pl = pv.lab[prm]; pl = pl[pl >= 0]
            vo = vv.lab[vx]; vo = vo[vo >= 0]
            share, inter = collections.Counter(pl.tolist()), collections.Counter(vo.tolist())
            scores = {}
            for o in set(share) | set(inter):
                s_v = inter[o] / max(len(vx) + n_vis[o] - inter[o], 1)
                scores[o] = {"both": (share[o] / len(pl) + s_v) / 2 if len(pl) else s_v, "voxel": s_v,
                             "prompt": share[o] / len(pl) if len(pl) else 0}[args.cue]
            if args.recent:                                # 2D IoU with recent objects' last masks (follows moved objects)
                m = lab == k
                for o, (to, mo) in last.items():
                    if t - to <= args.recent:
                        i = (m & mo).sum()
                        iou = i / (m | mo).sum() if i else 0
                        if iou >= args.recent_iou:
                            scores[o] = max(scores.get(o, 0), iou)
            if args.recent3d:                              # 3D overlap with recent objects' last points (follows moved objects)
                P = vox.xyz[(lg == k) & vox.ok]
                P = P[::max(1, len(P) // 1500)]
                info[k] = info[k] + (P,)
                use = {"all": True, "moving": True, "fallback": max(scores.values(), default=0) < args.min_score,
                       "fresh": len(vx) > 0 and (vv.lab[vx] < 0).mean() >= args.fresh}[args.r3_mode]   # fresh: the mask
                if len(P) and use:                         # lies mostly in space no object held before (something moved in)
                    tk, lo, hi = cKDTree(P), P.min(0) - args.near, P.max(0) + args.near
                    for o, (to, Q, tq, qlo, qhi) in last3.items():
                        if args.r3_mode == "moving" and moving.get(o, 0) < 2:
                            continue
                        if t - to <= args.recent3d and np.all(qlo <= hi) and np.all(qhi >= lo):
                            ov = min((tq.query(P, distance_upper_bound=args.near)[0] < args.near).mean(),
                                     (tk.query(Q, distance_upper_bound=args.near)[0] < args.near).mean())
                            scores[o] = max(scores.get(o, 0), ov)
            for o, score in scores.items():
                if score >= args.min_score:
                    cands.append((score, k, o))
        assign, used = {}, set()
        for score, k, o in sorted(cands, reverse=True):
            if k not in assign and o not in used:
                assign[k] = o; used.add(o)
        for k, (prm, vx, *P) in info.items():
            if k not in assign:
                assign[k] = len(seen); seen.append(0)
            seen[assign[k]] += 1
            if args.recent3d and len(P[0]):
                last3[assign[k]] = (t, P[0], cKDTree(P[0]), P[0].min(0), P[0].max(0))
                own = (vv.lab[vx] == assign[k]).mean() if len(vx) else 0   # off its own voxels: it moved
                moving[assign[k]] = moving.get(assign[k], 0) + 1 if own < 0.3 and seen[assign[k]] > 3 else 0
            if args.recent:
                last[assign[k]] = (t, lab == k)
            pv.add(prm, assign[k]); vv.add(vx, assign[k])
            if seen[assign[k]] >= args.min_frames and assign[k] not in rid:
                rid[assign[k]] = len(rid) + 1
        frames.append((lab, {k: rid.get(o, 0) for k, o in assign.items()}))
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}/{n_fr}: {len(seen)} objects", flush=True)

    out = run / "sam31" / args.tag
    (out / "merged/ids").mkdir(parents=True, exist_ok=True)
    rle, n_inst = {}, collections.Counter()
    for t, (lab, assign) in enumerate(frames):
        lut = np.zeros(int(lab.max()) + 1, np.uint16)
        for k, i in assign.items():
            lut[k] = i
        big = np.array(Image.fromarray(lut[lab]).resize((910, 910), Image.NEAREST))
        Image.fromarray(big).save(out / f"merged/ids/{t:06d}.png")
        ids = np.unique(big[big > 0])
        rle[t] = [{"obj_id": int(i), "prob": 1.0, "rle": mask_utils.encode(np.asfortranarray((big == i).astype(np.uint8)))} for i in ids]
        n_inst.update(ids.tolist())
    json.dump({"tag": args.tag, "method": "SAM 3 masks from 3D point prompts + online prompt/voxel-vote linking",
               "n_instances": len(rid), "objects_created": len(seen), "params": vars(args),
               "instances": {i: {"label": "", "n_frames": c} for i, c in n_inst.items()}}, open(out / "merged/tracks.json", "w"), indent=1)
    with gzip.open(out / "merged.pkl.gz", "wb") as fh:
        pickle.dump({"prompt": "merged", "frame_size": [910, 910], "frames": rle}, fh)
    print(f"{len(seen)} objects created, {len(rid)} seen in >= {args.min_frames} frames", flush=True)
    if not args.skip_inst3d:
        export_inst3d(run, args.tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="sam_fps10cm", help="sam_points/<src> per-frame masks")
    ap.add_argument("--tag", default="sam_fps10cm_online_obj")
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--stride", type=int, default=2, help="lift every N-th pixel")
    ap.add_argument("--cue", default="both", choices=["both", "voxel", "prompt"], help="linking evidence (ablation)")
    ap.add_argument("--min_score", type=float, default=0.3)
    ap.add_argument("--min_frames", type=int, default=3)
    ap.add_argument("--recent", type=int, default=0, help="also match objects seen in the last N frames by 2D IoU with their last mask (0 = off)")
    ap.add_argument("--recent_iou", type=float, default=0.5, help="--recent: min 2D IoU to count")
    ap.add_argument("--recent3d", type=int, default=0, help="also match objects seen in the last N frames by 3D overlap with their last points (0 = off)")
    ap.add_argument("--near", type=float, default=0.03, help="--recent3d: points overlap within this distance (m)")
    ap.add_argument("--r3_mode", default="all", choices=["all", "fallback", "moving", "fresh"],
                    help="--recent3d for every recent object, only masks without a voxel / prompt match, or only objects seen off their own voxels 2 frames in a row, or only masks mostly on unowned voxels (--fresh)")
    ap.add_argument("--fresh", type=float, default=0.5)
    ap.add_argument("--skip_inst3d", action="store_true", help="no viewer instance cloud (e.g. map_fuse.py runs label their own map)")
    main(ap.parse_args())
