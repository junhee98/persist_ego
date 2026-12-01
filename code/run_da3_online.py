"""DA3 with GT poses + intrinsics over a causal sliding window (online counterpart of run_da3_gt_pose.py).

Step after step, the next --new frames are inferred together with past frames only:
  recent      (--window - --new - --keyframes) earlier frames: the ones just before them, or with --span S spread
              evenly over the last S frames (longer camera baseline for the same window size)
  keyframes   (--keyframes > 0, --kf_inst F: per-frame instance pixel shares, frames x instances .npy) up to
              --keyframes older frames that show the most of the new frames' instances (histogram intersection / new
              frames' share, at least --kf_min), so places seen long before are inferred together with those views
With --min_baseline B a step whose window's camera centres span less than B m (little camera motion, e.g. the sequence
start) holds its new frames and takes the next --new ones too, until the span reaches B or the window is full, then infers
them together: DA3's scale comes from aligning camera centres, so a near-static window gets a wrong scale (rotation does
not constrain it; a motion-keyframe window, moved >= 0.15 m or turned >= 15 deg, was worse than --span: map F5 0.620 vs
0.640). The held frames' latency grows accordingly.
With --scale_ref the window's depth is scaled to the frames it shares with those already stored (median ratio of their
stored to their new depth, confident valid pixels): the scale follows the map instead of the window's camera motion,
so after the first window nothing is held (--min_baseline then applies to the first window only). --scale_ref always
chains every window (scale drift accumulates, e.g. +4.5 % on seq136); --scale_ref static only windows whose cameras
span < --min_baseline (DA3's GT-pose scale is unreliable there), the others keep DA3's own scale.
Only the new frames' outputs are stored and never revised. With --new 1 every frame uses frames <= itself only; with
--new k frames wait for up to k-1 later frames (latency k-1). Depth is put in GT metric scale by DA3's own alignment of
its predicted poses to the given ones (Umeyama), as in the chunked run; windows of 1-2 frames (sequence start with
--new 1 or 2) cannot be aligned and use DA3's own metric depth without pose conditioning. Writes <run>/<out>/ (camera_poses.txt,
results_output/frame_%d.npz, run.json) in the layout eval_depth.py and the lifting scripts read.

With --pred_pose no GT pose is used: DA3 runs without camera conditioning (its own poses, intrinsics and depth), and the
window is put into the frame of the frames already stored by one Sim(3): the window's past frames are stored frames, so
every pixel is a correspondence (window point vs stored point of the same pixel; valid, confident pixels, every
--stride-th; scale = median depth ratio, then a trimmed rigid fit). The first window fixes the world (frame 0 = identity, DA3's metric scale). DA3's own
intrinsics are off (fx 266-344 vs 255 on seq137); --calib_k infers each window a 2nd time conditioned on the calibrated K
(and, since DA3 takes K only with poses, the stored poses + the 1st pass' new ones), its raw output chained the same way.
--map_icp then refines each link by point-to-plane ICP of the whole window onto all stored frames fused into voxels, so
surfaces seen long before (revisits, the window's older views) pull the chain back instead of only the shared pixels.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from depth_anything_3.api import DepthAnything3

from export_viewer import cloud_mask, load_valid_mask, unproject
from run_da3_gt_pose import load_gt
from run_da3_streaming import DA3_REPO, PERSIST_EGO


def inst_keyframes(H, new, older, m, min_score):
    """Up to m frames of `older` sharing the most instance area with the new frames (score >= min_score)."""
    if m == 0 or not len(older):
        return []
    q = H[new].mean(0)
    score = np.minimum(H[older], q).sum(1) / max(q.sum(), 1e-6)
    o = np.argsort(-score)[:m]
    return sorted(np.asarray(older)[o[score[o] >= min_score]].tolist())


def recent_frames(s, m, span, contig=0):
    """The m frames before s: contiguous, or with span spread evenly over the last span frames (the contig frames just
    before s always included: moving things look the same in them)."""
    if m <= 0:
        return []
    if contig and span and s > m:
        near = list(range(max(0, s - min(contig, m)), s))
        far = recent_frames(near[0], m - len(near), span - len(near)) if near[0] > 0 else []
        return sorted(set(far + near))
    if span and s > m:
        return sorted(set(np.linspace(max(0, s - span), s - 1, m).round().astype(int).tolist()))
    return list(range(max(0, s - m), s))


def umeyama(P, Q, scale=True):
    """s, R, t with s R P + t ~ Q (s = 1 without scale)."""
    mp, mq = P.mean(0), Q.mean(0)
    A, B = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(B.T @ A / len(P))
    d = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ d @ Vt
    s = np.trace(np.diag(S) @ d) / (A ** 2).sum(1).mean() if scale else 1.0
    return s, R, mq - s * R @ mp


def sim3_to_stored(P, Q, ratio, iters=3):
    """Scale = median depth ratio of the shared pixels (stored / window), then a trimmed rigid fit (Kabsch) of the scaled
    points, refit on the points within 3 x the median residual."""
    s = float(np.median(ratio))
    keep = np.ones(len(P), bool)
    for _ in range(iters):
        _, R, t = umeyama(s * P[keep], Q[keep], scale=False)
        r = np.linalg.norm(s * P @ R.T + t - Q, axis=1)
        keep = r < 3 * np.median(r[keep])
    return s, R, t, float(np.median(r[keep])), float(keep.mean())


def c2w_of(pred):
    return np.linalg.inv(np.concatenate([pred.extrinsics, np.tile([[[0, 0, 0, 1]]], (len(pred.extrinsics), 1, 1))], 1))


def sim3_pose(c2w, sc, R, t):
    """Camera c2w of a window moved by x -> sc R x + t."""
    M = np.eye(4); M[:3, :3] = R @ c2w[:3, :3]; M[:3, 3] = sc * R @ c2w[:3, 3] + t
    return M


def pose_link(c2w_w, est, ratio):
    """Scale = median depth ratio; rotation = chordal mean of R_stored R_window^T; translation = median of the camera
    centres' offsets."""
    sc = float(np.median(ratio))
    U, _, Vt = np.linalg.svd(sum(e[:3, :3] @ w[:3, :3].T for e, w in zip(est, c2w_w)))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    t = np.median(est[:, :3, 3] - sc * c2w_w[:, :3, 3] @ R.T, 0)
    return sc, R, t


def to_stored(pred, depth, conf, win, new, est, store, valid, stride, anchor, link="points"):
    """Sim(3) taking the window to the stored frames by the shared pixels of its past frames within anchor frames of the
    new ones (0: all; first window: frame 0 is the world, scale 1)."""
    c2w_w = c2w_of(pred)
    old = [j for j, i in enumerate(win) if i not in new and (not anchor or i >= new[0] - anchor)]
    if not old:
        M = np.linalg.inv(c2w_w[0])
        return 1.0, M[:3, :3], M[:3, 3], {}
    P, Q, ratio = [], [], []
    for j in old:
        i = win[j]
        m = (cloud_mask(depth[j], conf[j], valid, 0.75, 0) & store[i][2])[::stride, ::stride]
        P.append(unproject(depth[j], pred.intrinsics[j], c2w_w[j])[::stride, ::stride][m])
        Q.append(unproject(store[i][0], store[i][1], est[i])[::stride, ::stride][m])
        ratio.append(store[i][0][::stride, ::stride][m] / depth[j][::stride, ::stride][m])
    P, Q, ratio = np.concatenate(P).astype(np.float64), np.concatenate(Q).astype(np.float64), np.concatenate(ratio)
    if link == "pose":
        sc, R, t = pose_link(c2w_w[old], est[[win[j] for j in old]], ratio)
        r = np.linalg.norm(sc * P @ R.T + t - Q, axis=1)
        res, inl = float(np.median(r)), 1.0
    else:
        sc, R, t, res, inl = sim3_to_stored(P, Q, ratio)
    return sc, R, t, {"scale": round(float(sc), 4), "residual": round(res, 4), "inliers": round(inl, 3)}


def points_normals(depth, K, c2w, mask, stride):
    """World points of the mask's every stride-th pixel and their normals (central differences, facing the camera; depth
    edges dropped)."""
    X = unproject(depth, K, c2w)
    dx, dy = X[1:-1, 2:] - X[1:-1, :-2], X[2:, 1:-1] - X[:-2, 1:-1]
    N = np.zeros_like(X); N[1:-1, 1:-1] = np.cross(dx, dy)
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
    N[(N * (X - c2w[:3, 3])).sum(-1) > 0] *= -1
    ok = np.zeros_like(mask); lim = 0.05 * depth[1:-1, 1:-1]
    ok[1:-1, 1:-1] = (np.linalg.norm(dx, axis=-1) < lim) & (np.linalg.norm(dy, axis=-1) < lim)
    m = (mask & ok)[::stride, ::stride]
    return X[::stride, ::stride][m], N[::stride, ::stride][m]


class VoxelMap:
    """--map_icp: the stored frames fused into voxels (mean point, mean normal)."""

    def __init__(self, voxel):
        self.v, self.key, self.acc = voxel, np.zeros(0, np.int64), np.zeros((0, 7))

    def add(self, X, N):
        c = np.floor(X / self.v).astype(np.int64) + (1 << 20)
        k = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
        self.key, inv = np.unique(np.concatenate([self.key, k]), return_inverse=True)
        a = np.concatenate([self.acc, np.c_[X, N, np.ones(len(X))]])
        self.acc = np.stack([np.bincount(inv, a[:, i], len(self.key)) for i in range(7)], 1)

    def points(self):
        N = self.acc[:, 3:6] / (np.linalg.norm(self.acc[:, 3:6], axis=1, keepdims=True) + 1e-12)
        return self.acc[:, :3] / self.acc[:, 6:], N


def icp_to_map(X, N, MX, MN, iters=12, dmax=(0.15, 0.05)):
    """Rigid R, t (x -> R x + t) moving the window's points onto the map: point-to-plane Gauss-Newton about the points'
    centroid, nearest map voxel within dmax (shrinking) with a similar normal, Huber weights."""
    from scipy.spatial import cKDTree
    tree, c = cKDTree(MX), X.mean(0)
    R, t = np.eye(3), np.zeros(3)
    for it in range(iters):
        Y, NY = X @ R.T + t, N @ R.T
        dm = dmax[0] + (dmax[1] - dmax[0]) * it / (iters - 1)
        d, j = tree.query(Y, distance_upper_bound=dm, workers=-1)
        ok = np.isfinite(d); ok[ok] = (NY[ok] * MN[j[ok]]).sum(1) > 0.8
        y, q, n = Y[ok] - c, MX[j[ok]] - c, MN[j[ok]]
        r = ((y - q) * n).sum(1)
        A = np.c_[np.cross(y, n), n]
        w = np.minimum(1, 0.02 / np.maximum(np.abs(r), 1e-9))
        x = np.linalg.solve(A.T @ (A * w[:, None]) + 1e-6 * np.eye(6), -A.T @ (w * r))
        th = np.linalg.norm(x[:3]); k = x[:3] / max(th, 1e-12)
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        dR = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
        R, t = dR @ R, dR @ (t - c) + c + x[3:]
    return R, t, float(ok.mean()), float(np.median(np.abs(r)))


def main(args):
    run = Path(args.output) / args.name
    fj = json.load(open(run / "frames/frames.json"))
    c2w, K = load_gt(Path(args.dataset) / fj["seq"], fj)
    n = len(c2w)
    paths = [str(run / f"frames/{i:06d}.jpg") for i in range(n)]
    out = run / (args.out or f"da3_online_w{args.window}_n{args.new}_kf{args.keyframes}"
                 + (f"_span{args.span}" if args.span else ""))
    H = np.load(args.kf_inst) if args.kf_inst else None
    (out / "results_output").mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "camera_poses.txt", c2w.reshape(n, 16))
    model = DepthAnything3.from_pretrained(DA3_REPO).to("cuda").eval()
    if args.pred_pose:                                  # stored frames: pose, depth, intrinsics, cloud pixels
        assert not args.min_baseline and not args.keyframes, "--pred_pose: GT poses / GT instances are not used"
        est, store = np.tile(np.eye(4), (n, 1, 1)), {}
        align0 = model._align_to_input_extrinsics_intrinsics
        valid = load_valid_mask(run / "valid_mask.png", 504, 504)
        vmap = VoxelMap(0.04)
    steps, t0 = [], time.time()
    stored = {}                                          # --scale_ref: frame -> stored depth
    s = 0
    while s < n:
        e = min(s + args.new, n)
        while True:                                     # --min_baseline: hold new frames while the camera barely moves
            m = args.window - (e - s) - args.keyframes
            recent = recent_frames(s, m, args.span, args.contig)
            P = c2w[recent + list(range(s, e)), :3, 3]
            if (not args.min_baseline or e == n or e - s + args.new > args.window - args.keyframes
                    or (args.scale_ref and s > 0)
                    or np.linalg.norm(np.ptp(P, 0)) >= args.min_baseline):
                break
            e = min(e + args.new, n)
        new = list(range(s, e))
        older = list(range(0, recent[0] if recent else s))
        kf = inst_keyframes(H, new, older, args.keyframes, args.kf_min) if args.keyframes else []
        win = kf + recent + new
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            if args.pred_pose:
                pred = model.inference([paths[i] for i in win])
            elif len(win) >= 3:
                pred = model.inference([paths[i] for i in win], extrinsics=np.linalg.inv(c2w[win]).astype(np.float32),
                                       intrinsics=np.repeat(K[None], len(win), 0), align_to_input_ext_scale=True)
            else:                                        # 1-2 views: no pose alignment possible, DA3's own metric depth
                pred = model.inference([paths[i] for i in win])
        conf = pred.conf - 1.0  # same offset as run_da3_gt_pose.py
        depth = np.squeeze(pred.depth, -1) if pred.depth.ndim == 4 else pred.depth
        step = {"new": [new[0], new[-1]], "window": len(win), "keyframes": kf}
        if args.pred_pose:
            sc, R, t, fit = to_stored(pred, depth, conf, win, new, est, store, valid, args.stride, args.anchor, args.link)
            if args.calib_k:                            # 2nd pass: the poses so far + the calibrated K, then chain again
                c2w_w = c2w_of(pred)
                guess = np.array([est[i] if i not in new else sim3_pose(c2w_w[j], sc, R, t) for j, i in enumerate(win)])
                d1 = np.median(depth[conf > np.median(conf)]) * sc
                model._align_to_input_extrinsics_intrinsics = lambda e, k, pr, a: pr     # raw prediction
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model.inference([paths[i] for i in win], extrinsics=np.linalg.inv(guess).astype(np.float32),
                                           intrinsics=np.repeat(K[None], len(win), 0))
                model._align_to_input_extrinsics_intrinsics = align0
                Kp = K.copy(); Kp[:2] *= pred.processed_images.shape[2] / (2 * K[0, 2])     # K at DA3's resolution
                pred.intrinsics = np.repeat(Kp[None], len(win), 0)   # the depth is for the K it was given
                conf = pred.conf - 1.0
                depth = np.squeeze(pred.depth, -1) if pred.depth.ndim == 4 else pred.depth
                sc, R, t, fit = to_stored(pred, depth, conf, win, new, est, store, valid, args.stride, args.anchor, args.link)
                if not fit:                             # first window: keep the 1st pass' metric scale
                    sc = d1 / np.median(depth[conf > np.median(conf)])
                    t = sc * t
            step.update(fit)
            c2w_w = c2w_of(pred)
            if args.map_icp and fit:                    # refine the link: the whole window onto the fused map
                X, N = map(np.concatenate, zip(*[points_normals(depth[j] * sc, pred.intrinsics[j], sim3_pose(c2w_w[j], sc, R, t),
                                                                cloud_mask(depth[j], conf[j], valid, 0.75, 0), 8) for j in range(len(win))]))
                dR, dt, inl, res = icp_to_map(X, N, *vmap.points())
                ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
                ok = ang < 5 and np.linalg.norm(dt) < 0.2 and inl > 0.3
                if ok:
                    R, t = dR @ R, dR @ t + dt
                step.update(icp_deg=round(float(ang), 3), icp_m=round(float(np.linalg.norm(dt)), 4), icp_inliers=round(inl, 3),
                            icp_residual=round(res, 4), icp_used=bool(ok))
            for j, i in enumerate(win):
                if i in new:
                    est[i] = sim3_pose(c2w_w[j], sc, R, t)
                    depth[j] = depth[j] * sc
                    store[i] = (depth[j].astype(np.float32), pred.intrinsics[j], cloud_mask(depth[j], conf[j], valid, 0.75, 0))
                    if args.map_icp:
                        vmap.add(*points_normals(depth[j], pred.intrinsics[j], est[i], store[i][2], args.stride))
        if args.scale_ref and not args.pred_pose:       # scale to the stored frames in the window
            ref = [(j, i) for j, i in enumerate(win) if i in stored]
            span = float(np.linalg.norm(np.ptp(c2w[win, :3, 3], 0)))
            if args.scale_ref == "static" and span >= args.min_baseline:
                ref = []                                 # enough camera motion: DA3's own GT-pose scale (no drift)
            if ref:
                r = np.concatenate([stored[i][(stored[i] > 0) & (depth[j] > 0) & (conf[j] > np.median(conf[j]))] /
                                    depth[j][(stored[i] > 0) & (depth[j] > 0) & (conf[j] > np.median(conf[j]))] for j, i in ref])
                sc_ref = float(np.median(r)) if len(r) > 100 else 1.0
                depth = depth * sc_ref
                step["scale_ref"] = round(sc_ref, 4)
            for j, i in enumerate(win):
                if i in new:
                    stored[i] = depth[j].astype(np.float32)
            for i in [i for i in stored if i < s - args.span - args.window]:
                del stored[i]
        for j, i in enumerate(win):
            if i in new:
                np.savez(out / f"results_output/frame_{i}.npz", image=pred.processed_images[j],   # uncompressed: 30x faster to write, 8x to read
                                    depth=depth[j], conf=conf[j], intrinsics=pred.intrinsics[j])
        steps.append(step)
        s = e
        if len(steps) % 25 == 1:
            print(f"frames {new[0]}-{new[-1]}: window {len(win)} ({len(kf)} keyframes) | {(time.time() - t0) / (new[-1] + 1):.2f} s/frame", flush=True)
    if args.pred_pose:
        np.savetxt(out / "camera_poses.txt", est.reshape(n, 16))
    json.dump({"window": args.window, "new": args.new, "keyframes": args.keyframes, "span": args.span,
               "min_baseline": args.min_baseline, "pred_pose": args.pred_pose, "map_icp": args.map_icp, "sec_per_frame": (time.time() - t0) / n,
               "steps": steps}, open(out / "run.json", "w"))
    print(f"done: {(time.time() - t0) / n:.2f} s/frame, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--window", type=int, default=16, help="frames per DA3 call (past + new)")
    ap.add_argument("--new", type=int, default=4, help="new frames per call (latency = new - 1 frames)")
    ap.add_argument("--keyframes", type=int, default=0, help="older frames picked by instance overlap (needs --kf_inst)")
    ap.add_argument("--span", type=int, default=0, help="spread the recent frames over the last span frames (0 = contiguous)")
    ap.add_argument("--kf_inst", default="", help="keyframes by instance overlap: per-frame instance shares (.npy)")
    ap.add_argument("--kf_min", type=float, default=0.3, help="--kf_inst: min overlap score of a keyframe")
    ap.add_argument("--contig", type=int, default=0, help="with --span: always include this many frames just before the new ones")
    ap.add_argument("--scale_ref", nargs="?", const="always", default=None, choices=["always", "static"],
                    help="scale windows to the stored frames they contain (no hold after the first window): always, or only near-static windows")
    ap.add_argument("--min_baseline", type=float, default=0, help="hold new frames until the window's camera centres "
                    "span this many m (or the window is full), then infer them together (0 = off)")
    ap.add_argument("--pred_pose", action="store_true", help="no GT poses: DA3's own, chained by Sim(3) to the stored frames")
    ap.add_argument("--calib_k", action="store_true", help="--pred_pose: infer each window again with the calibrated "
                    "K (DA3 takes K only with poses: the stored ones + the 1st pass' new ones)")
    ap.add_argument("--link", default="points", choices=["points", "pose"], help="--pred_pose: Sim(3) from the shared "
                    "pixels' points, or rotation / translation from the shared frames' poses (scale from the pixels either way)")
    ap.add_argument("--anchor", type=int, default=0, help="--pred_pose: fit the Sim(3) on the past frames within this "
                    "many frames of the new ones only (0 = all)")
    ap.add_argument("--map_icp", action="store_true", help="--pred_pose: refine each link by point-to-plane ICP of the "
                    "whole window onto the stored frames fused into 4 cm voxels (frame-to-map, as in KinectFusion)")
    ap.add_argument("--stride", type=int, default=4, help="--pred_pose: every stride-th pixel for the Sim(3)")
    ap.add_argument("--out", default="")
    main(ap.parse_args())
