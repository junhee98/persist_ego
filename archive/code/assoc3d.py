"""Online linking of per-frame SAM 3 masks into 3D instance tracks by 3D overlap + shared 3D prompts + DINO features.

Alternative to sam_points_assoc.py (voxel / prompt votes only). A track is an explicit 3D instance: its points (world,
2 cm voxels, latest observation per voxel), a DINOv3 feature per point, and the points of its last observation.
Per frame t, for every mask of the frame's label map (pixels lifted with the run's depth, every 2nd pixel):
  1 overlap   per nearby track: of the track points that frame t should see (in image, depth agrees), the share within
              --tol of the mask's points, and of the mask's points the share within --tol of the track's points;
              ov = min of the two. Tracks seen in the last --recent frames also use their last observation's points
              (no visibility test), so a moved object keeps its track; ov = max of both
  2 prompts   share of the mask's already-assigned 3D prompts that vote for the track (streaming majority vote)
  3 DINO      mean cosine between the mask points' features and their nearest track points' features
  4 score     (ov + prompt share) / 2 (ov alone if the mask has no assigned prompt), 0 if DINO < --min_dino;
              one-to-one, best first (confirmed tracks before candidates with --prefer_confirmed), score >= --min_score;
              otherwise a new track
  5 update    track points that frame t sees through (in front of the observed surface) are removed (the object moved
              or the point was wrong); the mask's points / features are added; prompts vote
  6 output    a track gets its id when seen for the --min_frames-th time, unless --merge of its points lie on a confirmed
              track that looks alike (DINO): then it merges into that one; frame t's ids are never revised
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
from scipy.spatial import cKDTree

from export_inst3d import export_inst3d
from export_viewer import load_valid_mask, unproject
from sam_points_assoc import Votes

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504


class Track:
    def __init__(self):
        self.P = np.zeros((0, 3), np.float32); self.F = np.zeros((0, 128), np.float32)
        self.last_t, self.last_P, self.seen = -1, None, 0
        self.lo = self.hi = None

    def add(self, P, F, voxel, cap):
        P, F = np.concatenate([P, self.P]), np.concatenate([F, self.F])        # newest first: kept per voxel
        _, first = np.unique(np.floor(P / voxel).astype(np.int64), axis=0, return_index=True)
        if len(first) > cap:
            first = np.random.default_rng(len(first)).choice(first, cap, replace=False)
        self.P, self.F = P[first], F[first]
        self.box()

    def box(self):
        self.lo, self.hi = (self.P.min(0), self.P.max(0)) if len(self.P) else (None, None)


def merge_target(tracks, o, confirmed, args):
    """Confirmed track holding >= --merge of track o's points (within --tol_merge), of whose points >= --merge_rev lie on o,
    with DINO >= --min_dino, if any."""
    tr, best = tracks[o], (args.merge, None)
    for c in confirmed:
        tc = tracks[c]
        if np.any(tr.lo > tc.hi + args.tol_merge) or np.any(tc.lo > tr.hi + args.tol_merge):
            continue
        d, j = cKDTree(tc.P).query(tr.P, distance_upper_bound=args.tol_merge)
        hit = d < args.tol_merge
        if hit.mean() < best[0] or np.mean(np.sum(tr.F[hit] * tc.F[j[hit]], 1)) < args.min_dino:
            continue
        if args.merge_rev and (cKDTree(tr.P).query(tc.P, distance_upper_bound=args.tol_merge)[0] < args.tol_merge).mean() < args.merge_rev:
            continue                                                   # o is only a small part of c (e.g. a book on a shelf)
        best = (hit.mean(), c)
    return best[1]


def project(P, w2c, K, D, valid, tol):
    """Per point: visible at this frame (in image, depth agrees) and seen-through (in front of the observed surface)."""
    Pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]; ok = z > 0.05
    u = np.round(Pc[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
    v = np.round(Pc[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
    ok &= (u >= 0) & (u < S) & (v >= 0) & (v < S)
    ok[ok] &= valid[v[ok], u[ok]]
    d = np.where(ok, D[v.clip(0, S - 1), u.clip(0, S - 1)], 0)
    ok &= d > 0
    t = tol[0] + tol[1] * z
    return ok & (np.abs(d - z) < t), ok & (z < d - 3 * t)


def main(args):
    run = Path(args.output) / args.name
    src = Path(args.output) / (args.mask_run or args.name) / "sam_points" / args.src
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
    valid = load_valid_mask(run / "valid_mask.png", S, S)
    feats = np.load(Path(args.output) / args.feat_run / "feat3d" / args.feat / "feats.npy", mmap_mode="r")
    fi = np.arange(S) * feats.shape[1] // S
    gv, gu = np.mgrid[1:S:2, 1:S:2]
    tol = (args.tol, args.tol_rel)
    tracks, pv, rid, frames = [], Votes(), {}, []
    for t in range(args.frames or len(c2w)):
        z = np.load(run / f"da3/results_output/frame_{t}.npz"); D, K = z["depth"], z["intrinsics"]
        w2c = np.linalg.inv(c2w[t])
        s = np.load(src / f"frame_{t:06d}.npz"); lab = s["label"]
        X = unproject(D, K, c2w[t])
        Fr = np.asarray(feats[t], np.float32)
        uv = s["uv"].astype(int).clip(0, S - 1); p_in = lab[uv[:, 1], uv[:, 0]]
        pv.grow(int(s["idx"].max()) + 1 if len(s["idx"]) else 0)
        # this frame's masks as 3D point sets
        ms = {}
        for k in np.unique(lab[lab > 0]).tolist():
            mm = (lab[gv, gu] == k) & valid[gv, gu] & (D[gv, gu] > 0)
            v, u = gv[mm], gu[mm]
            f = Fr[fi[v], fi[u]]; f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-6
            P = X[v, u].astype(np.float32)
            q = slice(None, None, max(1, len(P) // args.match_pts))           # subset used for matching
            ms[k] = dict(P=P, F=f, Q=P[q], FQ=f[q], prm=s["idx"][p_in == k], tree=cKDTree(P[q]) if len(P) else None,
                         lo=P.min(0) if len(P) else None, hi=P.max(0) if len(P) else None)
        # live tracks (confirmed, or candidates seen in the last --recent frames) whose box is near some mask
        live = [o for o, tr in enumerate(tracks) if tr.lo is not None and (o in rid or t - tr.last_t <= args.recent)]
        boxes = [(m["lo"] - args.near, m["hi"] + args.near) for m in ms.values() if m["tree"] is not None]
        near = {}
        for o in live:
            tr = tracks[o]
            rec = t - tr.last_t <= args.recent
            if not rec and not any(np.all(tr.lo <= hi) and np.all(tr.hi >= lo) for lo, hi in boxes):
                continue
            vis, thru = project(tr.P, w2c, K, D, valid, tol)
            near[o] = dict(vis=vis, thru=thru, tree=cKDTree(tr.P), rec=cKDTree(tr.last_P) if rec else None,
                           lo=tr.lo, hi=tr.hi)
        cands = []
        for k, m in ms.items():
            if m["tree"] is None:
                continue
            pl = pv.lab[m["prm"]]; pl = pl[pl >= 0]
            share = collections.Counter(pl.tolist())
            for o, nb in near.items():
                tr = tracks[o]
                if np.any(m["lo"] > nb["hi"] + args.near) or np.any(nb["lo"] > m["hi"] + args.near):
                    continue
                ov = 0.0
                tv = tr.P[nb["vis"]]
                thr_m = tol[0] + tol[1] * np.linalg.norm(m["Q"] - c2w[t][:3, 3], axis=1)
                d_mt, j_mt = nb["tree"].query(m["Q"], distance_upper_bound=thr_m.max())   # mask points -> track points
                hit = d_mt < thr_m
                if len(tv) >= 10:
                    tv = tv[::max(1, len(tv) // args.match_pts)]
                    thr_t = tol[0] + tol[1] * np.linalg.norm(tv - c2w[t][:3, 3], axis=1)
                    s1 = (m["tree"].query(tv, distance_upper_bound=thr_t.max())[0] < thr_t).mean()
                    ov = {"min": min, "max": max, "mean": lambda a, b: (a + b) / 2, "track": lambda a, b: a, "mask": lambda a, b: b}[args.ov](s1, hit.mean())
                if nb["rec"] is not None:
                    d_r = nb["rec"].query(m["Q"], distance_upper_bound=args.tol_recent)[0]
                    s2 = (m["tree"].query(tr.last_P, distance_upper_bound=args.tol_recent)[0] < args.tol_recent).mean()
                    ov = max(ov, min((d_r < args.tol_recent).mean(), s2))
                if ov <= 0 and not share[o]:
                    continue
                dino = float(np.mean(np.sum(m["FQ"][hit] * tr.F[j_mt[hit]], 1))) if hit.sum() >= 5 else None
                if dino is not None and dino < args.min_dino:
                    continue
                score = (ov + share[o] / len(pl)) / 2 if len(pl) else ov
                if args.share_bonus:                                  # shared prompts may raise the score, never lower it
                    score = max(score, ov)
                if score >= args.min_score:
                    cands.append((score, k, o, hit.mean()))
        assign, used = {}, set()
        order = (lambda c: (c[2] in rid, c[0])) if args.prefer_confirmed else (lambda c: c[0])
        for score, k, o, h in sorted(cands, key=order, reverse=True):  # confirmed tracks first: an old track at
                                                                       # the same place beats a fresh candidate
            if k not in assign and (o not in used or (args.many and h >= args.many)):   # --many: parts of one object
                assign[k] = o; used.add(o)
        for o, nb in near.items():                                         # carve points seen through
            if nb["thru"].any():
                tracks[o].P, tracks[o].F = tracks[o].P[~nb["thru"]], tracks[o].F[~nb["thru"]]
                tracks[o].box()
        for k, m in ms.items():
            if k not in assign:
                assign[k] = len(tracks); tracks.append(Track())
            o = assign[k]; tr = tracks[o]
            tr.seen += 1
            if len(m["P"]):
                tr.add(m["P"], m["F"], args.voxel, args.cap)
                tr.last_P, tr.last_t = m["Q"], t
            pv.add(m["prm"], o)
            if tr.seen >= args.min_frames and o not in rid:
                c = merge_target(tracks, o, [c for c in rid if tracks[c].lo is not None], args)
                if c is None:
                    rid[o] = max(rid.values(), default=0) + 1
                else:                                                  # same place and look as a confirmed track: merge
                    tracks[c].add(tr.P, tr.F, args.voxel, args.cap)
                    tracks[c].last_P, tracks[c].last_t = tr.last_P, t
                    pv.lab[pv.lab == o] = c
                    rid[o] = rid[c]
                    tr.P, tr.F = tr.P[:0], tr.F[:0]; tr.box()
        frames.append((lab, {k: rid.get(o, 0) for k, o in assign.items()}))
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}/{len(c2w)}: {len(tracks)} tracks, {len(set(rid.values()))} ids", flush=True)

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
    json.dump({"tag": args.tag, "method": "3D instance tracks: 3D overlap + 3D prompt votes + DINOv3", "n_instances": len(set(rid.values())),
               "objects_created": len(tracks), "params": vars(args),
               "instances": {i: {"label": "", "n_frames": c} for i, c in n_inst.items()}}, open(out / "merged/tracks.json", "w"), indent=1)
    with gzip.open(out / "merged.pkl.gz", "wb") as fh:
        pickle.dump({"prompt": "merged", "frame_size": [910, 910], "frames": rle}, fh)
    print(f"{len(tracks)} tracks, {len(rid)} seen in >= {args.min_frames} frames, {len(set(rid.values()))} ids", flush=True)
    if not args.skip_inst3d:
        export_inst3d(run, args.tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth", help="run with depth + poses")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--mask_run", default=None, help="run whose sam_points/<src> masks to link (default --name)")
    ap.add_argument("--src", default="sam_fps10cm")
    ap.add_argument("--tag", default="assoc3d")
    ap.add_argument("--feat_run", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_map")
    ap.add_argument("--feat", default="dinov3_vitl16")
    ap.add_argument("--voxel", type=float, default=0.02, help="track point spacing (m)")
    ap.add_argument("--cap", type=int, default=6000, help="max points per track")
    ap.add_argument("--match_pts", type=int, default=1500, help="points per mask / visible track part used for matching")
    ap.add_argument("--tol", type=float, default=0.02, help="overlap distance: tol + tol_rel * range (m)")
    ap.add_argument("--tol_rel", type=float, default=0.01)
    ap.add_argument("--near", type=float, default=0.3, help="only tracks whose box is within this of the mask's (m)")
    ap.add_argument("--recent", type=int, default=3, help="tracks seen in the last N frames also match by their last points")
    ap.add_argument("--tol_recent", type=float, default=0.05, help="overlap distance to the last points (m)")
    ap.add_argument("--ov", default="min", choices=["min", "max", "mean", "track", "mask"], help="combine the two overlap shares")
    ap.add_argument("--min_dino", type=float, default=0.5)
    ap.add_argument("--min_score", type=float, default=0.3)
    ap.add_argument("--prefer_confirmed", type=int, default=1, help="match confirmed tracks before candidate tracks")
    ap.add_argument("--share_bonus", type=int, default=0, help="score = max(ov, (ov + prompt share) / 2)")
    ap.add_argument("--many", type=float, default=0, help="a mask lying this much on a track may join it even if another mask took it (0 = one-to-one)")
    ap.add_argument("--merge", type=float, default=0.5, help="a new track whose points lie this much on a confirmed track (and look alike) merges into it; >1 = off")
    ap.add_argument("--tol_merge", type=float, default=0.03, help="(m)")
    ap.add_argument("--merge_rev", type=float, default=0.0, help="--merge also needs this share of the confirmed track on the new one")
    ap.add_argument("--min_frames", type=int, default=3)
    ap.add_argument("--skip_inst3d", action="store_true")
    ap.add_argument("--frames", type=int, default=0, help="only the first N frames (quick tests)")
    main(ap.parse_args())
