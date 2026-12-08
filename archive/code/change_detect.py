"""Per-frame geometric change against the last few frames (depth + poses only, no masks).

For frame t and each past frame k in t - --offsets (every 2nd pixel, 252 x 252 grid):
  appeared   a point of frame t lies where frame k's ray went further (frame k saw through it): that space was empty
             at k, so something moved in (or is moving)
  vanished   a point frame k saw is now seen through by frame t: whatever was there has left; marked at the pixel of
             frame t it projects to (the surface visible there is static: this marks emptied space in front of it, for
             deleting 3D prompts / votes, not a dynamic image region)
The two frames' depth scales are aligned first (--align: median depth ratio of consistently seen points).
A pixel counts if any past frame says so (tolerance --tol + --tol_rel * depth; "seen through" uses the nearest depth in a
--win px window, so 1-2 px misalignment at silhouettes does not count); pixels near depth edges (--edge) are
skipped (grazing surfaces, interpolated depth); small specks (< --min_px) are dropped.
Only recent frames are compared, so an object that has been resting for longer than the largest offset is static.
Writes <run>/change/<tag>/frame_%06d.npz (appeared, vanished: bool 252 x 252), stats.json (vs GT moving objects when
--eval) and <run>/viewer/videos/change_<tag>.mp4 (--video).
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from export_viewer import load_valid_mask, unproject

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504


def project(X, w2c, K):
    Pc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]
    u = np.round(Pc[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
    v = np.round(Pc[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
    return u, v, z


def main(args):
    run = Path(args.output) / args.name
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
    valid = load_valid_mask(run / "valid_mask.png", S, S)
    gv, gu = np.mgrid[1:S:2, 1:S:2]
    out = run / "change" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    cache = {}

    def frame(t):
        if t not in cache:
            z = np.load(run / f"da3/results_output/frame_{t}.npz")
            D, K = z["depth"], z["intrinsics"]
            ok = valid[gv, gu] & (D[gv, gu] > 0)
            if args.edge:                                # skip depth edges / grazing surfaces (log-depth jump per px)
                L = np.log(np.maximum(D, 1e-3))
                g = np.maximum(np.abs(np.diff(L, axis=0, append=L[-1:])), np.abs(np.diff(L, axis=1, append=L[:, -1:])))
                ok &= ndimage.maximum_filter(g, 5)[gv, gu] < args.edge
            Dn = D                                       # nearest depth around each pixel: 1-2 px misalignment
            if args.win > 1:                             # between frames must not look like seen-through space
                Dn = ndimage.minimum_filter(np.where(D > 0, D, np.inf), args.win)
                Dn = np.where(np.isfinite(Dn), Dn, 0)
            cache[t] = dict(D=D, Dn=Dn, K=K, ok=ok, X=unproject(D, K, c2w[t])[gv, gu], w2c=np.linalg.inv(c2w[t]))
            for o in [o for o in cache if o < t - max(args.offsets) - 1]:
                del cache[o]
        return cache[t]

    def tol(z):
        return args.tol + args.tol_rel * z

    def scale(d, z, inn):
        """Depth scale between the two frames (median depth ratio over points both see consistently): per-frame depth
        (e.g. DA3 windows) may differ by a few %, which would push whole walls past the tolerance. 1 with --align 0."""
        if not args.align:
            return 1.0
        ok = inn & (d > 0) & (z > 0.05)
        r = np.log(np.maximum(d[ok], 1e-3) / z[ok])
        r = r[np.abs(r) < args.align]
        return float(np.exp(np.median(r))) if len(r) > 100 else 1.0

    n = args.frames or len(c2w)
    for t in range(n):
        a = frame(t)
        app, van = np.zeros(gv.shape, bool), np.zeros(gv.shape, bool)
        for off in args.offsets:
            if t - off < 0:
                continue
            b = frame(t - off)
            # appeared: frame t's points, seen through by frame k
            X = a["X"][a["ok"]]
            u, v, z = project(X, b["w2c"], b["K"])
            inn = (z > 0.05) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
            inn[inn] &= valid[v[inn], u[inn]]
            d = np.where(inn, b["Dn"][v.clip(0, S - 1), u.clip(0, S - 1)], 0)
            z = z * scale(d, z, inn)
            hit = inn & (d > 0) & (d > z + tol(z))
            m = np.zeros(gv.shape, bool); m[a["ok"]] = hit
            app |= m
            # vanished: frame k's points, seen through by frame t
            Y = b["X"][b["ok"]]
            u, v, z = project(Y, a["w2c"], a["K"])
            inn = (z > 0.05) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
            inn[inn] &= valid[v[inn], u[inn]]
            d = np.where(inn, a["Dn"][v.clip(0, S - 1), u.clip(0, S - 1)], 0)
            z = z * scale(d, z, inn)
            hit = inn & (d > 0) & (d > z + tol(z))
            hit[hit] &= a["ok"][v[hit] // 2, u[hit] // 2]
            van[v[hit] // 2, u[hit] // 2] = True
        van = ndimage.binary_closing(van, iterations=2)  # projected points are scattered: close the gaps
        for m in (app, van):                             # drop specks
            m[:] = ndimage.binary_opening(m)
            lab, k = ndimage.label(m)
            if k:
                size = ndimage.sum(m, lab, np.arange(1, k + 1))
                m[:] = np.isin(lab, 1 + np.flatnonzero(size >= args.min_px))
        np.savez_compressed(out / f"frame_{t:06d}.npz", appeared=app, vanished=van)
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}/{n}: appeared {app.mean():.3f}, vanished {van.mean():.3f}", flush=True)
    if args.eval:
        evaluate(run, out, n, args)
    if args.video:
        video(run, out, n, args)


def gt_masks(run, args):
    """Per frame: GT moving-object masks (252 grid) with speed > 5 cm/s, and all GT object ids."""
    from eval_move import gt_objects
    from eval_sam31 import load_gt_mask
    objs, seq, fj, tf = gt_objects(run, args.dataset)
    sel = ((np.arange(1, S, 2) + 0.5) * 910 / S).astype(int)
    def get(t):
        gt = load_gt_mask(seq, tf[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 1)[sel][:, sel]
        mov = {u: gt == u for u, o in objs.items() if o["speed"][t] > 0.05}
        return gt, mov, objs
    return get


def evaluate(run, out, n, args):
    """Moving GT objects (speed > 5 cm/s): share of their pixels marked appeared, and share of frames with >= 30% of the
    object marked; false alarms: appeared pixels outside objects that ever move, per frame (valid share). Vanished is not a
    pixel class of frame t (the visible surface behind the emptied space is static); it is used in 3D only."""
    get = gt_masks(run, args)
    valid = load_valid_mask(run / "valid_mask.png", S, S)[1::2, 1::2]
    cov, det, fa, fa_still = [], [], [], []
    for t in range(n):
        z = np.load(out / f"frame_{t:06d}.npz"); app, van = z["appeared"], z["vanished"]
        gt, mov, objs = get(t)
        allmov = np.zeros_like(app)
        for u in objs:
            allmov |= gt == u                            # any object that moves at some time
        for u, m in mov.items():
            if m.sum() >= 50:
                c = (app & m).sum() / m.sum()
                cov.append(c); det.append(c >= 0.3)
        f = (app & ~allmov).sum() / valid.sum()
        fa.append(f)
        if not mov:
            fa_still.append(f)
    res = {"moving_obj_frames": len(cov), "appeared_cover_mean": float(np.mean(cov)), "detected_30pct": float(np.mean(det)),
           "false_change_px_mean": float(np.mean(fa)), "false_change_px_p90": float(np.percentile(fa, 90)),
           "false_change_px_no_motion_mean": float(np.mean(fa_still)), "params": vars(args)}
    json.dump(res, open(out / "stats.json", "w"), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "params"}))


def video(run, out, n, args):
    """RGB | appeared (red) / vanished (blue) | GT objects moving now (green)."""
    get = gt_masks(run, args) if args.eval else None
    vdir = run / "viewer/videos"; vdir.mkdir(parents=True, exist_ok=True)
    W = 3 if get else 2
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W * S}x{S}",
                           "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                           str(vdir / f"change_{args.tag}.mp4")], stdin=subprocess.PIPE)
    for t in range(n):
        img = cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg")), (S, S), interpolation=cv2.INTER_AREA)
        z = np.load(out / f"frame_{t:06d}.npz")
        up = lambda m: cv2.resize(m.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST).astype(bool)
        a, v = up(z["appeared"]), up(z["vanished"])
        p = (img * 0.5).astype(np.uint8)
        p[v] = (0.3 * img[v] + 0.7 * np.array((230, 120, 40))).astype(np.uint8)
        p[a] = (0.3 * img[a] + 0.7 * np.array((40, 40, 230))).astype(np.uint8)   # appeared on top
        panels = [img.copy(), p]
        cv2.putText(panels[0], f"frame {t}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(p, "appeared (red) / vanished (blue)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        if get:
            gt, mov, objs = get(t)
            g = (img * 0.5).astype(np.uint8)
            for m in mov.values():
                m = up(m); g[m] = (0.3 * img[m] + 0.7 * np.array((60, 200, 60))).astype(np.uint8)
            cv2.putText(g, "GT moving now (green)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            panels.append(g)
        ff.stdin.write(np.ascontiguousarray(np.hstack(panels)).tobytes())
    ff.stdin.close(); ff.wait()
    print(f"-> {vdir}/change_{args.tag}.mp4  (/data/{args.name}/videos/change_{args.tag}.mp4)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth", help="run with depth + poses")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--tag", default="recent")
    ap.add_argument("--offsets", type=int, nargs="+", default=[3, 6, 10, 20, 30], help="past frames to compare with")
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--tol_rel", type=float, default=0.03)
    ap.add_argument("--min_px", type=int, default=20, help="min component size (252 grid)")
    ap.add_argument("--align", type=float, default=0.15, help="align the two frames' depth scale (median log ratio within +-this; 0 = off)")
    ap.add_argument("--win", type=int, default=5, help="seen through only if the nearest depth in this window (px) is beyond the point")
    ap.add_argument("--edge", type=float, default=0.05, help="skip pixels within 2 px of a log-depth jump above this (0 = off)")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--video", action="store_true")
    main(ap.parse_args())
