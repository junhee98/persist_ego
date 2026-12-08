"""Online linking of per-frame SAM 3 masks (sam_points.py) into 3D instance tracks by accumulated-voxel overlap.

Geometry only (no appearance features); the 3D prompts add a long-term memory. Per frame t:
  1 lift      every 2nd pixel of each mask -> 3 cm voxel (run depth + pose). Pixels near the image border or a depth
              edge (--border / --edge px) are unreliable: used for matching, not added to tracks
  2 tracks    a track is the set of voxels it was ever observed on (accumulated, never thinned); each voxel keeps up
              to --slots owning tracks, so a whole and its parts can share voxels
  3 score     per overlapping track o: overlap coefficient |M & T_o| / min(|M|, |T_o|) (a partial view still matches a
              big track) blended with IoU (--iou_w), and the share of the mask's assigned 3D prompts that vote for o;
              score = max of the two
  4 assign    masks in order of size (largest first), each to its best track with score >= --min_score (ties: the
              higher IoU, i.e. the more specific track); a track may take several masks (whole + parts) unless --one;
              else new track
  5 merge     (--merge) other tracks the mask overlaps by >= --merge are merged into the older one, unless the two
              were ever seen as separate masks in one frame (a book and its shelf never merge)
  6 output    a track gets its id when seen in --min_frames frames; frame t's ids are never revised
Writes sam31/<tag>/merged (ids, tracks.json, merged.pkl.gz) like sam_points_assoc.py, plus the viewer's inst3d.
"""

import argparse
import collections
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from scipy import ndimage

from export_inst3d import export_inst3d
from export_viewer import load_valid_mask, unproject
from sam_points_assoc import Votes

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504


class VoxelOwners:
    """voxel key -> row; per row up to `slots` owning tracks (-1 = free)."""
    def __init__(self, slots):
        self.rows, self.own = {}, np.full((1 << 16, slots), -1, np.int32)

    def lookup(self, keys):
        r = np.fromiter((self.rows.setdefault(int(k), len(self.rows)) for k in keys), np.int64, len(keys))
        if len(self.rows) > len(self.own):
            self.own = np.concatenate([self.own, np.full((max(len(self.own), len(self.rows) - len(self.own)), self.own.shape[1]), -1, np.int32)])
        return r

    def add(self, rows, o, size):
        """Give track o the voxels `rows` (free slot, else replace the owner with the most voxels)."""
        rows = rows[~(self.own[rows] == o).any(1)]
        if not len(rows):
            return
        own = self.own[rows]
        free = own < 0
        slot = np.where(free.any(1), free.argmax(1), np.where(own >= 0, size[np.maximum(own, 0)], -1).argmax(1))
        old = own[np.arange(len(rows)), slot]
        np.subtract.at(size, old[old >= 0], 1)
        self.own[rows, slot] = o
        size[o] += len(rows)


def main(args):
    run = Path(args.output) / args.name
    src = Path(args.output) / (args.mask_run or args.name) / "sam_points" / args.src
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
    valid = load_valid_mask(run / "valid_mask.png", S, S)
    gv, gu = np.mgrid[args.stride // 2:S:args.stride, args.stride // 2:S:args.stride]
    border = np.minimum.reduce([gv, gu, S - 1 - gv, S - 1 - gu]) >= args.border
    vox = VoxelOwners(args.slots)
    pv = Votes()
    size = np.zeros(1 << 16, np.int64)                    # voxels per track
    seen, first, rid, parent = [], [], {}, []             # frames seen, first frame, output id, merged into
    sep = set()                                           # track pairs seen as separate masks in one frame
    find = lambda o: o if parent[o] == o else find(parent[o])
    frames, n_merge = [], 0
    for t in range(args.frames or len(c2w)):
        z = np.load(run / f"da3/results_output/frame_{t}.npz"); D, K = z["depth"], z["intrinsics"]
        s = np.load(src / f"frame_{t:06d}.npz"); lab = s["label"]
        uv = s["uv"].astype(int).clip(0, S - 1); p_in = lab[uv[:, 1], uv[:, 0]]
        pv.grow(int(s["idx"].max()) + 1 if len(s["idx"]) else 0)
        ok = valid[gv, gu] & (D[gv, gu] > 0)
        rel = border.copy()
        if args.edge:                                     # far from depth edges (relative depth jump > 5%)
            Dg = D[gv, gu]
            jump = np.zeros_like(ok)
            jump[1:] |= np.abs(np.log(np.maximum(Dg[1:], 1e-3) / np.maximum(Dg[:-1], 1e-3))) > 0.05
            jump[:, 1:] |= np.abs(np.log(np.maximum(Dg[:, 1:], 1e-3) / np.maximum(Dg[:, :-1], 1e-3))) > 0.05
            rel &= ~ndimage.binary_dilation(jump, iterations=max(1, args.edge // 2))
        X = unproject(D, K, c2w[t])[gv, gu]
        ijk = np.floor(X[ok] / args.voxel).astype(np.int64) + (1 << 20)
        keys = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
        R = np.full(gv.shape, -1, np.int64)
        uk, inv = np.unique(keys, return_inverse=True)
        R[ok] = vox.lookup(uk)[inv.ravel()]
        if len(parent) + 256 > len(size):                 # room for this frame's new tracks
            size = np.concatenate([size, np.zeros(len(size), np.int64)])
        lg = lab[gv, gu]
        ms = []
        for k in np.unique(lab[lab > 0]).tolist():
            sel = (lg == k) & (R >= 0)
            rows = np.unique(R[sel])
            if not len(rows):
                continue
            ms.append(dict(k=k, rows=rows, add=np.unique(R[sel & rel]) if not rel.all() else rows,
                           prm=s["idx"][p_in == k], n=int(sel.sum())))
        ms.sort(key=lambda m: -m["n"])                    # largest first
        assign, taken = {}, set()                         # taken: tracks already given a mask (--one)
        for m in ms:
            own = vox.own[m["rows"]]
            own = own[own >= 0]
            cnt = collections.Counter(find(o) for o in own.tolist()) if len(own) else collections.Counter()
            pl = pv.lab[m["prm"]]; pl = pl[pl >= 0]
            share = collections.Counter(find(o) for o in pl.tolist())
            cands = []
            for o in set(cnt) | set(share):
                if o in taken:
                    continue
                inter = cnt[o]
                ovc = inter / max(min(len(m["rows"]), size[o]), 1)
                iou = inter / max(len(m["rows"]) + size[o] - inter, 1)
                sc = max((1 - args.iou_w) * ovc + args.iou_w * iou, share[o] / len(pl) if len(pl) else 0)
                if sc >= args.min_score:
                    cands.append((sc, iou, o, ovc))
            if cands:
                _, _, o, _ = max(cands)
                if args.merge:                            # other tracks this mask also covers: merge (older survives)
                    for sc, _, b, ovc in cands:
                        if b != o and ovc >= args.merge and (min(o, b), max(o, b)) not in sep:
                            a, b = min(o, b), max(o, b)
                            parent[b] = a; n_merge += 1
                            hit = (vox.own == b)
                            r_b = np.flatnonzero(hit.any(1))
                            vox.own[hit] = -1; size[b] = 0
                            vox.add(r_b, a, size)
                            pv.lab[pv.lab == b] = a
                            seen[a] = max(seen[a], seen[b])
                            if b in rid and a not in rid:
                                rid[a] = rid[b]
                            o = a
            else:
                o = len(parent); parent.append(o); seen.append(0); first.append(t)
            assign[m["k"]] = o
            if args.one:
                taken.add(o)
            vox.add(m["add"], o, size)
            pv.add(m["prm"], o)
        assign = {k: find(o) for k, o in assign.items()}
        tr = sorted(set(assign.values()))
        sep.update((a, b) for i, a in enumerate(tr) for b in tr[i + 1:])
        for o in tr:
            seen[o] += 1
            if seen[o] >= args.min_frames and o not in rid:
                rid[o] = max(rid.values(), default=0) + 1
        frames.append((lab, {k: rid.get(o, 0) for k, o in assign.items()}))
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}/{len(c2w)}: {len(parent)} tracks, {len(set(rid.values()))} ids, {n_merge} merges, "
                  f"{len(vox.rows)} voxels", flush=True)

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
    json.dump({"tag": args.tag, "method": "3D tracks: accumulated-voxel overlap coefficient + 3D prompt votes",
               "n_instances": len(set(rid.values())), "objects_created": len(parent), "merges": n_merge, "params": vars(args),
               "instances": {i: {"label": "", "n_frames": c} for i, c in n_inst.items()}}, open(out / "merged/tracks.json", "w"), indent=1)
    with gzip.open(out / "merged.pkl.gz", "wb") as fh:
        pickle.dump({"prompt": "merged", "frame_size": [910, 910], "frames": rle}, fh)
    print(f"{len(parent)} tracks, {len(set(rid.values()))} ids, {n_merge} merges", flush=True)
    if not args.skip_inst3d:
        export_inst3d(run, args.tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth", help="run with depth + poses")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--mask_run", default=None, help="run whose sam_points/<src> masks to link (default --name)")
    ap.add_argument("--src", default="sam_fps10cm")
    ap.add_argument("--tag", default="track3d")
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--stride", type=int, default=2, help="lift every N-th pixel")
    ap.add_argument("--slots", type=int, default=4, help="owning tracks per voxel")
    ap.add_argument("--min_score", type=float, default=0.4)
    ap.add_argument("--iou_w", type=float, default=0, help="score = (1 - w) overlap coefficient + w IoU (w > 0 prefers tracks of the mask's size)")
    ap.add_argument("--one", type=int, default=0, help="one mask per track per frame")
    ap.add_argument("--merge", type=float, default=0, help="merge other tracks a mask overlaps by this much (0 = off)")
    ap.add_argument("--border", type=int, default=0, help="pixels this close to the image border are not added to tracks")
    ap.add_argument("--edge", type=int, default=0, help="pixels this close to a depth edge are not added to tracks")
    ap.add_argument("--min_frames", type=int, default=3)
    ap.add_argument("--frames", type=int, default=0, help="only the first N frames (quick tests)")
    ap.add_argument("--skip_inst3d", action="store_true")
    main(ap.parse_args())
