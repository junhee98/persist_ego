"""Static instances from accumulated SAM co-membership of 3D points (whole sequence, then a decision).

Units: --voxel cells of the MPS points (static assumption). Per frame: every SAM candidate (sam_cands.py: all prompts,
all 3 candidates, weight = predicted IoU x stability) and the frame's points; for each pair of points closer than
--radius in 3D, the frame's together ratio = (weight of candidates holding both) / (weight of candidates holding either).
Accumulated per voxel pair as the mean over the frames that saw both (>= --min_frames). Instances: voxels joined by
pairs whose mean ratio >= --join (union-find). Writes <run>/cocluster/<tag>.npz: voxel keys, centres, instance per voxel,
and the edge list with its mean ratio and frame count."""

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name; cd = run / "sam_points" / args.src / "cands"
    keys = {}                                              # voxel key -> index
    cen = []
    acc = {}                                               # (a, b) -> [sum ratio, frames]
    n = len(list(cd.glob("frame_*.npz")))
    for t in range(0, n, args.stride):
        c = np.load(cd / f"frame_{t}.npz"); pz = np.load(run / f"da3/mps_points/frame_{t}.npz")
        npts = int(c["n_points"])
        if npts < 2 or len(c["q"]) == 0:
            continue
        sel = np.isin(c["level"], args.levels)               # SAM's candidate slots used
        C = np.unpackbits(c["pts"][sel], axis=1, count=npts).astype(bool)     # [cands, points]
        w = (c["q"] * c["stab"])[sel].astype(np.float64)
        if not len(w):
            continue
        Cs = sp.csr_matrix(C.astype(np.float64))
        d = np.asarray(Cs.T @ w).ravel()                    # weight of candidates holding each point
        xyz = pz["xyz"].astype(np.float64)
        ijk = np.floor(xyz / args.voxel).astype(np.int64)
        vid = np.empty(npts, np.int64)
        for i, k in enumerate(map(tuple, ijk)):
            j = keys.get(k)
            if j is None:
                j = keys[k] = len(keys); cen.append((np.array(k) + 0.5) * args.voxel)
            vid[i] = j
        pairs = cKDTree(xyz).query_pairs(args.radius, output_type="ndarray")
        if not len(pairs):
            continue
        a, b = pairs[:, 0], pairs[:, 1]
        ok = (d[a] > 0) & (d[b] > 0) & (vid[a] != vid[b])
        a, b = a[ok], b[ok]
        G = (Cs.multiply(w[:, None]).tocsc()[:, a].multiply(Cs.tocsc()[:, b])).sum(0).A1   # weight holding both
        r = G / (d[a] + d[b] - G)
        va, vb = np.minimum(vid[a], vid[b]), np.maximum(vid[a], vid[b])
        e = va * (1 << 32) + vb
        ue, inv = np.unique(e, return_inverse=True)        # one vote per voxel pair per frame (mean over its point pairs)
        rs = np.bincount(inv, weights=r) / np.bincount(inv)
        for k_, r_ in zip(ue.tolist(), rs.tolist()):
            s = acc.get(k_)
            if s is None:
                acc[k_] = [r_, 1]
            else:
                s[0] += r_; s[1] += 1
        if t % 100 < args.stride:
            print(f"frame {t}: {npts} points, {len(C)} candidates, {len(keys)} voxels, {len(acc)} voxel pairs", flush=True)
    E = np.array(list(acc.keys()), np.int64); S_ = np.array(list(acc.values()))
    ea, eb = E >> 32, E & ((1 << 32) - 1); mean, cnt = S_[:, 0] / S_[:, 1], S_[:, 1]
    parent = np.arange(len(keys))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in np.flatnonzero((mean >= args.join) & (cnt >= args.min_frames)):
        ra, rb = find(ea[i]), find(eb[i])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    inst = np.array([find(i) for i in range(len(keys))])
    _, inst = np.unique(inst, return_inverse=True)
    out = run / "cocluster"; out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{args.tag}.npz", keys=np.array(list(keys.keys()), np.int64), centres=np.array(cen, np.float32),
                        inst=inst, ea=ea, eb=eb, mean=mean.astype(np.float32), cnt=cnt.astype(np.int32), voxel=args.voxel)
    print(f"{len(keys)} voxels, {len(E)} pairs, {inst.max() + 1} instances -> {out / args.tag}.npz", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="sam_mps")
    ap.add_argument("--tag", default="cc")
    ap.add_argument("--voxel", type=float, default=0.04)
    ap.add_argument("--radius", type=float, default=0.10, help="point pairs closer than this (m) in a frame")
    ap.add_argument("--join", type=float, default=0.5, help="mean together ratio to be one instance")
    ap.add_argument("--min_frames", type=int, default=2)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2], help="SAM candidate slots (0 sub-part, 1 part, 2 whole)")
    main(ap.parse_args())
