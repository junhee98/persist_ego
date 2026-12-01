"""Spread 3D point prompts evenly over each chunk's point cloud (farthest-point sampling, as in SAMPro3D, per chunk).

For every viewer chunk cloud (viewer/pcd/chunk_%02d.xyz, points ordered by first-observed frame): voxel-downsample to
--spacing / 2 (one point per voxel, earliest first), then farthest-point sampling until the farthest remaining point is
closer than --spacing to the chosen set (or --max_per_chunk). The prompt count therefore follows the surface area the
chunk covers, not a fixed number. Each prompt keeps the frame that first observed it, so the viewer can grow them with
playback.

Writes output/<name>/viewer/prompts/<tag>/chunk_%02d.xyz (float32, sorted by first frame), meta.json
({spacing, chunks: [{id, n, counts}]}) and updates viewer/prompts/index.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from export_viewer import voxel_select

PERSIST_EGO = Path(__file__).resolve().parents[1]


def fps(xyz, spacing, max_n):
    """Farthest-point sampling from the point nearest the centroid until coverage radius < spacing."""
    d = np.full(len(xyz), np.inf)
    idx = [int(np.argmin(((xyz - xyz.mean(0)) ** 2).sum(1)))]
    while len(idx) < max_n:
        d = np.minimum(d, ((xyz - xyz[idx[-1]]) ** 2).sum(1))
        far = int(np.argmax(d))
        if d[far] < spacing ** 2:
            break
        idx.append(far)
    return np.array(idx), float(np.sqrt(d.max()))


def main(args):
    run = Path(args.output) / args.name
    V = run / "viewer"
    vmeta = json.load(open(V / "meta.json"))
    tag = args.tag or f"fps{int(round(args.spacing * 100))}cm"
    out = V / "prompts" / tag
    out.mkdir(parents=True, exist_ok=True)
    chunks, total = [], 0
    for ch in vmeta["chunks"]:
        k, (s, e) = ch["id"], ch["owned"]
        xyz = np.fromfile(V / f"pcd/chunk_{k:02d}.xyz", np.float32).reshape(-1, 3)
        frame = s + np.searchsorted(np.asarray(ch["counts"]), np.arange(len(xyz)), side="right")
        sub = voxel_select(xyz, args.spacing / 2)                  # earliest point per voxel, input order
        idx, radius = fps(xyz[sub].astype(np.float64), args.spacing, args.max_per_chunk)
        pts, fr = xyz[sub][idx], frame[sub][idx]
        o = np.argsort(fr, kind="stable")
        pts[o].astype(np.float32).tofile(out / f"chunk_{k:02d}.xyz")
        counts = np.searchsorted(fr[o], np.arange(s, e), side="right").tolist()
        chunks.append({"id": k, "n": int(len(idx)), "counts": counts, "radius": round(radius, 3)})
        total += len(idx)
        print(f"chunk {k:2d}: {len(xyz):8d} points -> {len(sub):7d} voxels -> {len(idx):5d} prompts (coverage radius {radius:.3f} m)", flush=True)
    json.dump({"spacing": args.spacing, "n": total, "chunks": chunks}, open(out / "meta.json", "w"))
    idx_path = V / "prompts" / "index.json"
    json.dump(sorted(set(json.load(open(idx_path)) if idx_path.exists() else []) | {tag}), open(idx_path, "w"))
    print(f"{total} prompts in {len(chunks)} chunks -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--spacing", type=float, default=0.10, help="target distance between prompts (m)")
    ap.add_argument("--max_per_chunk", type=int, default=20000)
    ap.add_argument("--tag", default=None)
    main(ap.parse_args())
