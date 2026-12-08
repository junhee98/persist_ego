"""DA3 depth vs Aria MPS semi-dense points (global_points.csv.gz, same world as the GT poses).

Per frame: confident semi-dense points (dist_std < --max_std) projected with the GT pose; per 4 px cell only the nearest
point is kept. Points hidden behind surfaces without semi-dense points of their own, and thin structures DA3 smooths
over, still remain, so the ratio r = DA3 depth / point depth has a core near 1 and long tails; hence:
  delta<1.05/1.10  share of points with |r - 1| < 5 % / 10 %        (accuracy; mean over frames)
  scale            median r over the points with 0.8 < r < 1.25 per frame
  scale jump       |log scale(t) - log scale(t-1)|                  (frame-to-frame consistency)
Writes da3/eval_depth.json (or <out>).
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from export_viewer import load_valid_mask
from run_da3_gt_pose import ROT90

PERSIST_EGO = Path(__file__).resolve().parents[1]


def load_points(seq_dir, frames_json, max_std):
    a = np.loadtxt(gzip.open(seq_dir / "global_points.csv.gz"), delimiter=",", skiprows=1, usecols=(2, 3, 4, 6))
    a = a[a[:, 3] < max_std, :3]
    tf = {f["image_path"]: f for f in json.load(open(seq_dir / "transforms.json"))["frames"]}
    c0 = np.array(tf[frames_json["frames"][0]["src_image"]]["transform_matrix"]) @ ROT90.T   # world = first camera
    w = np.linalg.inv(c0)
    return a @ w[:3, :3].T + w[:3, 3]


def main(args):
    run = Path(args.output) / args.name
    da3 = run / args.da3
    fj = json.load(open(run / "frames/frames.json"))
    P = load_points(Path(args.dataset) / fj["seq"], fj, args.max_std)
    c2w = np.loadtxt(da3 / "camera_poses.txt").reshape(-1, 4, 4)
    valid = load_valid_mask(run / "valid_mask.png", 504, 504)
    d105, d110, scale, frames = [], [], [], []
    for t in range(0, len(c2w), args.step):
        z = np.load(da3 / f"results_output/frame_{t}.npz")
        D, K = z["depth"], z["intrinsics"]
        w2c = np.linalg.inv(c2w[t])
        pc = P @ w2c[:3, :3].T + w2c[:3, 3]
        zc = pc[:, 2]; f = zc > 0.1
        u, v, zc = pc[f, 0] / zc[f] * K[0, 0] + K[0, 2], pc[f, 1] / zc[f] * K[1, 1] + K[1, 2], zc[f]
        ok = (u >= 0) & (v >= 0) & (u < 504) & (v < 504)
        u, v, zc = u[ok].astype(int), v[ok].astype(int), zc[ok]
        ok = valid[v, u]
        u, v, zc = u[ok], v[ok], zc[ok]
        cell = (v // 4) * 126 + u // 4                       # nearest point per 4 px cell
        o = np.lexsort((zc, cell)); first = np.r_[True, cell[o][1:] != cell[o][:-1]]
        u, v, zc = u[o][first], v[o][first], zc[o][first]
        d = D[v, u]; ok = d > 0
        if ok.sum() < args.min_points:
            continue
        r = d[ok] / zc[ok]
        core = r[(r > 0.8) & (r < 1.25)]
        if len(core) < args.min_points:
            continue
        d105.append(np.mean(np.abs(r - 1) < 0.05)); d110.append(np.mean(np.abs(r - 1) < 0.10))
        scale.append(np.median(core)); frames.append(t)
    scale = np.array(scale)
    jump = np.abs(np.diff(np.log(scale)))
    res = {"frames": len(frames), "step": args.step, "delta_1.05": float(np.mean(d105)), "delta_1.10": float(np.mean(d110)),
           "scale_median": float(np.median(scale)), "scale_spread_p5_p95": [float(np.percentile(scale, 5)), float(np.percentile(scale, 95))],
           "scale_jump_mean": float(jump.mean()), "scale_jump_p99": float(np.percentile(jump, 99)), "scale_jump_max": float(jump.max())}
    json.dump({**res, "per_frame": {"frame": frames, "scale": scale.tolist(), "delta_1.05": [float(x) for x in d105]}},
              open(args.out or da3 / "eval_depth.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--da3", default="da3", help="DA3 output dir inside the run (camera_poses.txt, results_output/)")
    ap.add_argument("--max_std", type=float, default=0.01, help="semi-dense points with dist_std below this (m)")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--min_points", type=int, default=50)
    ap.add_argument("--out", default="")
    main(ap.parse_args())
