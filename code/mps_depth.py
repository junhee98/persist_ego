"""MPS semidense points as the 3D input (no DA3): writes run <name>_mps whose da3/results_output/frame_t.npz depth is
a sparse depth map of the raw MPS points observed within --window s of the frame, seen from the RGB camera.
  - points: all semidense points (no global filter), but not the uncertain ones (inv_dist_std >= --max_inv_std)
  - observed now: a point counts in frame t if a SLAM camera observed it within --window s (moving objects included)
  - occlusion: each point is splatted over --splat px, nearest on top; inside each SAM mask only the front-most depth
    cluster is kept (consecutive depths split at a gap > --gap0 + --gap_rel x depth): the SLAM cameras sit beside the
    RGB camera and see past a near object, so background points also land in its mask
The other inputs (frames, poses, SAM masks, prompts) are linked from the source run."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from export_viewer import load_valid_mask

PERSIST_EGO = Path(__file__).resolve().parents[1]
from export_viewer import S


def front(z, gap0, gap_rel, min_pts):
    """Depth limit of the front-most cluster of depths z (clusters of < min_pts points are skipped)."""
    zs = np.sort(z)
    cut = np.flatnonzero(np.diff(zs) > gap0 + gap_rel * zs[:-1])
    lo = 0
    for c in list(cut) + [len(zs) - 1]:
        if c + 1 - lo >= min_pts:
            return zs[c]
        lo = c + 1
    return zs[-1]


def intrinsics(fj):
    """The frames' pinhole K (frames.json) at the 504 px working resolution."""
    k, f = fj["K"], S / fj["K"]["w"]
    return np.array([[k["fx"] * f, 0, (k["cx"] + 0.5) * f - 0.5], [0, k["fy"] * f, (k["cy"] + 0.5) * f - 0.5], [0, 0, 1]])


def frame_points(args):
    """Per frame t: (t, u, v, z, xyz, uid) of the points the RGB camera sees (504 px, camera depth z, run-world xyz), the
    front-most cluster kept inside each SAM mask."""
    src = Path(args.output) / args.src
    fj = json.load(open(src / "frames/frames.json")); fr = fj["frames"]
    seq = next((PERSIST_EGO / "dataset").glob(f"*/processed/{fj['seq']}"))            # ADT, AEA, ...
    mps = next(seq.parents[1].glob(f"raw/{fj['seq']}_M*")) / "mps/slam"
    c2w = np.loadtxt(src / "da3/camera_poses.txt").reshape(-1, 4, 4)
    # ADT world -> run world: the run's poses are the RGB poses of transforms.json up to a rigid change (camera centres)
    tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    q = np.array([np.array(tf[f["src_image"]]["transform_matrix"])[:3, 3] for f in fr]); p = c2w[:len(q), :3, 3]
    mq, mp = q.mean(0), p.mean(0); U, _, Vt = np.linalg.svd((p - mp).T @ (q - mq))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt
    pts = pd.read_csv(mps / "semidense_points.csv.gz", usecols=["uid", "px_world", "py_world", "pz_world", "inv_dist_std"])
    pts = pts[pts.inv_dist_std < args.max_inv_std]
    xyz = (pts[["px_world", "py_world", "pz_world"]].to_numpy() - mq) @ R.T + mp
    uid2i = pd.Series(np.arange(len(pts)), index=pts.uid.to_numpy())
    obs = pd.read_csv(mps / "semidense_observations.csv.gz", usecols=["uid", "frame_tracking_timestamp_us"])
    obs = obs[obs.uid.isin(uid2i.index)]
    ot = obs.frame_tracking_timestamp_us.to_numpy(); o = np.argsort(ot, kind="stable"); ot, ou = ot[o], obs.uid.to_numpy()[o]
    del obs
    K = intrinsics(fj)
    valid = load_valid_mask(src / "valid_mask.png", S, S)
    occl_px = int(round(K[0, 0] * np.tan(np.radians(args.occl))))
    for t in range(len(fr)):
        ts = fr[t]["timestamp"] / 1e3
        a, b = np.searchsorted(ot, [ts - args.window * 1e6, ts + args.window * 1e6])
        Ui = uid2i[np.unique(ou[a:b])].to_numpy(); W = xyz[Ui]; Ui = pts.uid.to_numpy()[Ui]
        X = (W - c2w[t][:3, 3]) @ c2w[t][:3, :3]          # world -> camera (OpenCV)
        ok = X[:, 2] > 0.05; X, W, Ui = X[ok], W[ok], Ui[ok]; z = X[:, 2]
        u = np.round(K[0, 0] * X[:, 0] / z + K[0, 2]).astype(int); v = np.round(K[1, 1] * X[:, 1] / z + K[1, 2]).astype(int)
        ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
        ok[ok] &= valid[v[ok], u[ok]]                      # no image there: no point
        u, v, z, W, Ui = u[ok], v[ok], z[ok], W[ok], Ui[ok]
        if args.occl:                                      # mask-free: a point with a much nearer point within
            Z = np.full((S, S), np.inf)                    #   --occl degrees is hidden
            np.minimum.at(Z, (v, u), z)
            n = ndimage.minimum_filter(Z, 2 * occl_px + 1)[v, u]
            keep = z <= n + args.gap0 + args.gap_rel * n
        else:
            lab = np.load(src / f"sam_points/{args.sam}/frame_{t:06d}.npz")["label"]
            keep = np.ones(len(z), bool); k = lab[v, u]
            for m in np.unique(k[k > 0]):
                s = np.flatnonzero(k == m)
                keep[s] = z[s] <= front(z[s], args.gap0, args.gap_rel, max(3, int(0.05 * len(s))))
        yield t, u[keep], v[keep], z[keep], W[keep], Ui[keep]


def main(args):
    """Writes da3/mps_points/frame_t.npz (the points: MPS uid, pixel, depth, xyz) and da3/results_output/frame_t.npz
    (depth: the points splatted --splat px, nearest on top; conf 1; intrinsics;
    image) into --dst; inputs (frames, poses, valid mask, chunks) linked from --src. --dst = --src rewrites in place
    (e.g. a second pass with the run's own SAM masks, --occl 0)."""
    import cv2
    src = Path(args.output) / args.src; dst = Path(args.output) / args.dst
    (dst / "da3/results_output").mkdir(parents=True, exist_ok=True)
    for f in ("frames", "valid_mask.png", "da3/camera_poses.txt", "da3/chunks.json", "da3/run.json"):
        if not (dst / f).exists() and (src / f).exists():
            os.symlink((src / f).resolve(), dst / f)
    K = intrinsics(json.load(open(src / "frames/frames.json")))
    r = args.splat; dy, dx = np.mgrid[-r:r + 1, -r:r + 1]; dy, dx = dy.ravel(), dx.ravel()
    npts = []
    (dst / "da3/mps_points").mkdir(exist_ok=True)
    for t, u, v, z, W, Ui in frame_points(args):
        np.savez_compressed(dst / f"da3/mps_points/frame_{t}.npz", uid=Ui, u=u.astype(np.int16), v=v.astype(np.int16),
                            z=z.astype(np.float32), xyz=W.astype(np.float32))   # the points this frame sees (uid: MPS point)
        D = np.full((S, S), np.inf, np.float32)
        uu, vv = (u[:, None] + dx).ravel(), (v[:, None] + dy).ravel(); zz = np.repeat(z, len(dx))
        ok = (uu >= 0) & (uu < S) & (vv >= 0) & (vv < S)
        np.minimum.at(D, (vv[ok], uu[ok]), zz[ok])         # nearest on top
        D[~np.isfinite(D)] = 0
        img = cv2.cvtColor(cv2.resize(cv2.imread(str(src / f"frames/{t:06d}.jpg")), (S, S), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        np.savez_compressed(dst / f"da3/results_output/frame_{t}.npz", depth=D, conf=np.ones_like(D), intrinsics=K, image=img)
        npts.append(len(z))
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}: points median {np.median(npts):.0f}, depth coverage {(D > 0).mean():.2f}", flush=True)
    json.dump(vars(args) | {"points_per_frame_median": float(np.median(npts))}, open(dst / f"da3/mps_{args.occl}.json", "w"), indent=1)


def add_args(ap):
    ap.add_argument("--src", required=True, help="source run (frames, poses, SAM masks) under --output")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--sam", default="sam_v3f", help="sam_points/<sam>: masks for the front-most cluster")
    ap.add_argument("--window", type=float, default=0.05, help="observed within this many s of the frame")
    ap.add_argument("--max_inv_std", type=float, default=0.005, help="drop points with inverse-distance std >= this")
    ap.add_argument("--occl", type=float, default=0, help="mask-free occlusion: neighbourhood radius (degrees; 0 = front cluster in each SAM mask)")
    ap.add_argument("--gap0", type=float, default=0.1, help="front cluster: depth gap that splits (m) ...")
    ap.add_argument("--gap_rel", type=float, default=0.1, help="... plus this x depth")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--splat", type=int, default=2, help="splat radius (px at 504)")
    main(ap.parse_args())
