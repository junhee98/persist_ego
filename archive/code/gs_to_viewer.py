"""Show a gs_refine.py model in the viewer: replaces viewer/pcd of its run (written by export_viewer.py, which also
provides the images / depth panels) with the Gaussian centres (opacity >= --min_opacity, --voxel downsampled, own
colours). Each Gaussian is listed under the frame whose camera centre is nearest, so "grow" still plays back.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from export_viewer import voxel_select

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name
    g = np.load(run / "da3/gaussians.npz")
    keep = g["opacity"] >= args.min_opacity
    xyz, rgb = g["means"][keep], g["colors"][keep]
    sel = voxel_select(xyz, args.voxel)
    xyz, rgb = xyz[sel].astype(np.float32), (rgb[sel] * 255).clip(0, 255).astype(np.uint8)
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
    frame = cKDTree(c2w[:, :3, 3]).query(xyz)[1]
    meta = json.load(open(run / "viewer/meta.json"))
    for ch in meta["chunks"]:
        s, e = ch["owned"]
        m = (frame >= s) & (frame < e)
        o = np.argsort(frame[m], kind="stable")
        xyz[m][o].tofile(run / f"viewer/pcd/chunk_{ch['id']:02d}.xyz")
        rgb[m][o].tofile(run / f"viewer/pcd/chunk_{ch['id']:02d}.rgb")
        ch["n_points"] = int(m.sum())
        ch["counts"] = np.searchsorted(frame[m][o], np.arange(s, e), side="right").tolist()
    meta["voxel"], meta["cloud"] = args.voxel, "gaussian centres (gs_to_viewer.py)"
    json.dump(meta, open(run / "viewer/meta.json", "w"))
    print(f"{len(xyz)} Gaussians (of {len(g['means'])}) -> {run / 'viewer/pcd'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--min_opacity", type=float, default=0.5)
    ap.add_argument("--voxel", type=float, default=0.02)
    main(ap.parse_args())
