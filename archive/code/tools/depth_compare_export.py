"""Export for viewer/depth.html: DA3 depth aligned to each frame's MPS points, two inputs side by side.
  full: DA3 on the full undistorted frame (the image SAM 3 gets in the MPS pipeline), <q>_full_gtpose
  crop: DA3 on the 910 x 910 centre crop, <q>_crop_gtpose
Alignment per frame (no GT): z ~ s d + c by trimmed least squares on the frame's MPS points, then a smooth log-ratio
correction (Gaussian-weighted from the inlier points). GT depth only for the error maps / numbers.
Writes <q>_mps/viewer/depthcmp/: meta.json, f<t>_{rgb,full,crop,gt,efull,ecrop}.jpg, f<t>.bin (3D points).
usage: depth_compare_export.py [--seq <q>] [--step 2] [--px 3]"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_viewer import load_valid_mask
from mps_align import align

ap = argparse.ArgumentParser(); ap.add_argument("--seq", default="Apartment_release_decoration_skeleton_seq137")
ap.add_argument("--step", type=int, default=2); ap.add_argument("--px", type=int, default=3, help="3D point every px pixels")
args = ap.parse_args()
O = Path(__file__).resolve().parents[2] / "output"; q = args.seq
R = {"full": O / f"{q}_full_gtpose", "crop": O / f"{q}_crop_gtpose"}
G = {"full": O / f"{q}_full_gtpose_gtdepth", "crop": O / f"{q}_crop_gtpose_gtdepth"}
mps = O / f"{q}_mps"; out = mps / "viewer/depthcmp"; out.mkdir(parents=True, exist_ok=True)
S = 504; n = len(list((R["full"] / "da3/results_output").glob("frame_*.npz")))
c2w = np.loadtxt(mps / "da3/camera_poses.txt").reshape(-1, 4, 4)
valid = {"full": load_valid_mask(mps / "valid_mask.png", S, S), "crop": np.ones((S, S), bool)}
c0, c1 = round(249 / 1408 * S), round(1159 / 1408 * S)   # crop box in the full 504 grid
SIG = {"full": 25, "crop": 25 * 254.77 / 164.66}          # same angular smoothing in both grids


def cmap(x, lo, hi, m, code=cv2.COLORMAP_TURBO):
    img = cv2.applyColorMap((np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), code); img[~m] = 0
    return img


def cloud(D, K, T, rgb, m, px):
    v, u = np.mgrid[0:S:px, 0:S:px]; d = D[v, u]; k = m[v, u] & (d > 0); u, v, d = u[k], v[k], d[k]
    X = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d, np.ones_like(d)], 1) @ T.T
    return X[:, :3].astype(np.float16), rgb[v, u]


def stats(e):
    return {"med": round(float(np.median(e)), 4), "in10": round(float(np.mean(e < .1)), 3), "n": int(len(e))} if len(e) else None


frames = []
for t in range(0, n, args.step):
    T = c2w[t]; p = np.load(mps / f"da3/mps_points/frame_{t}.npz")
    xyz_c = (np.c_[p["xyz"], np.ones(len(p["xyz"]))] @ np.linalg.inv(T).T)[:, :3]
    dep, gt, K, img, npts = {}, {}, {}, {}, {}
    for k in ("full", "crop"):
        z = np.load(R[k] / f"da3/results_output/frame_{t}.npz"); K[k] = z["intrinsics"].astype(np.float64); img[k] = z["image"]
        gt[k] = np.load(G[k] / f"da3/results_output/frame_{t}.npz")["depth"].astype(np.float64)
        dep[k], npts[k] = align(z["depth"].astype(np.float64), K[k], xyz_c, valid[k], SIG[k])
    m = {k: valid[k] & (gt[k] > 0) & (dep[k] > 0) for k in dep}
    err = {k: np.abs(dep[k] - gt[k]) / np.maximum(gt[k], 1e-3) for k in dep}
    inc = np.zeros((S, S), bool); inc[c0:c1, c0:c1] = True
    st = {"full": stats(err["full"][m["full"]]), "full_in_crop": stats(err["full"][m["full"] & inc]), "crop": stats(err["crop"][m["crop"]]),
          "mps_full": npts["full"], "mps_crop": npts["crop"]}
    lo, hi = np.percentile(gt["full"][m["full"]], [2, 98])
    pad = lambda a: cv2.copyMakeBorder(cv2.resize(a, (c1 - c0, c1 - c0), interpolation=cv2.INTER_AREA), c0, S - c1, c0, S - c1, cv2.BORDER_CONSTANT)
    ims = {"rgb": cv2.cvtColor(img["full"], cv2.COLOR_RGB2BGR), "gt": cmap(gt["full"], lo, hi, m["full"]), "full": cmap(dep["full"], lo, hi, valid["full"]),
           "crop": pad(cmap(dep["crop"], lo, hi, dep["crop"] > 0)), "efull": cmap(err["full"], 0, .3, m["full"], cv2.COLORMAP_INFERNO),
           "ecrop": pad(cmap(err["crop"], 0, .3, m["crop"], cv2.COLORMAP_INFERNO))}
    for k, a in ims.items():
        cv2.imwrite(str(out / f"f{t}_{k}.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 88])
    # 3D: full, crop, gt (full-frame GT depth), MPS points; xyz float16 then rgb uint8 per set
    sets = {"full": cloud(dep["full"], K["full"], T, img["full"], valid["full"], args.px), "crop": cloud(dep["crop"], K["crop"], T, img["crop"], valid["crop"], args.px),
            "gt": cloud(gt["full"], K["full"], T, img["full"], m["full"], args.px)}
    u, v = p["u"].astype(int), p["v"].astype(int); sets["mps"] = (p["xyz"].astype(np.float16), img["full"][v, u])
    blob, cnt = b"", {}
    for k, (X, C) in sets.items():
        cnt[k] = len(X); blob += X.tobytes() + C.astype(np.uint8).tobytes() + b"\0" * ((-len(X) * 9) % 4)
    (out / f"f{t}.bin").write_bytes(blob)
    frames.append({"t": t, "c2w": np.round(T, 5).tolist(), "counts": cnt, "stats": st, "range": [round(float(lo), 2), round(float(hi), 2)]})
    if t % 50 < args.step:
        print(t, st, flush=True)
json.dump({"seq": q, "order": ["full", "crop", "gt", "mps"], "frames": frames}, open(out / "meta.json", "w"))
print(f"{len(frames)} frames -> {out}")
