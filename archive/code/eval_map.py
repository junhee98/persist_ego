"""Geometry of a map run (map_fuse.py output) against the same map built from GT depth (same poses, same world).

  acc_med / acc<2,5,10cm   map point -> nearest reference point: median distance, share within 2 / 5 / 10 cm (accuracy)
  comp<5cm                 reference point -> nearest map point within 5 cm (completeness; the reference has no conf
                           filter, so this is only comparable between map runs of the same source)
  F5                       harmonic mean of acc<5cm and comp<5cm
  dup_3cm                  share of points with a point added >= 64 frames apart within 3 cm (a revisit re-adding a
                           surface the map already holds; 100k sampled points)
With --align (runs with their own poses) the map is first moved by the Sim(3) fit of its camera centres to the
reference's (the usual ATE alignment), so only the drift within the run counts.
Prints one JSON line per run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_da3_online import umeyama

PERSIST_EGO = Path(__file__).resolve().parents[1]


def load(run):
    V = run / "viewer"
    meta = json.load(open(V / "meta.json"))
    xyz, frm = [], []
    for ch in meta["chunks"]:
        p = np.fromfile(V / f"pcd/chunk_{ch['id']:02d}.xyz", np.float32).reshape(-1, 3)
        xyz.append(p); frm.append(ch["owned"][0] + np.searchsorted(np.asarray(ch["counts"]), np.arange(len(p)), side="right"))
    return np.concatenate(xyz), np.concatenate(frm)


def main(args):
    out = Path(args.output)
    ref = load(out / args.ref)[0]
    ref_tree = cKDTree(ref)
    for name in args.names:
        xyz, frm = load(out / name)
        if args.align:
            E = np.loadtxt(out / name / "da3/camera_poses.txt").reshape(-1, 4, 4)[:, :3, 3]
            T = np.loadtxt(out / args.ref / "da3/camera_poses.txt").reshape(-1, 4, 4)[:, :3, 3]
            sc, R, t = umeyama(E, T)
            xyz = (sc * xyz.astype(np.float64) @ R.T + t).astype(np.float32)
        d = ref_tree.query(xyz, workers=-1)[0]
        dc = cKDTree(xyz).query(ref, distance_upper_bound=0.05, workers=-1)[0]
        acc5, comp5 = float((d < 0.05).mean()), float((dc < 0.05).mean())
        tree = cKDTree(xyz)
        s = np.random.default_rng(0).choice(len(xyz), min(len(xyz), 100000), replace=False)
        dup = float(np.mean([(np.abs(frm[n] - frm[i]) >= 64).any() for i, n in zip(s, tree.query_ball_point(xyz[s], 0.03))]))
        r = {"n_points": len(xyz), "acc_med": float(np.median(d)), "acc<2cm": float((d < 0.02).mean()), "acc<5cm": acc5,
             "acc<10cm": float((d < 0.10).mean()), "comp<5cm": comp5, "F5": 2 * acc5 * comp5 / (acc5 + comp5), "dup_3cm": dup}
        print(name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="map runs in --output")
    ap.add_argument("--ref", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_map")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--align", action="store_true", help="Sim(3)-align each map by its camera centres first")
    main(ap.parse_args())
