"""Instance ids for the viewer's regular point cloud.

Rebuilds exactly the points of export_viewer.py (same filter, voxel and order, read from viewer/meta.json) and labels
each point with the instance id of the pixel it came from, so the viewer only recolors its chunk clouds: chunk
selection and "grow" behave the same in RGB and instance mode, and moved objects leave the same trails.

Reads  output/<name>/sam31/<tag>/merged/ids/%06d.png (per-frame instance ids, e.g. from online_lift.py),
       output/<name>/da3/* and output/<name>/viewer/meta.json
Writes output/<name>/viewer/inst3d/<tag>/chunk_%02d.ids (uint16 per point, aligned with viewer/pcd/chunk_%02d.xyz),
       instances.json (per id: color, points, frames seen, first/last frame, 3D center) and meta.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from export_sam31_viewer import color
from export_viewer import chunk_ownership, cloud_mask, load_valid_mask, unproject, voxel_select

PERSIST_EGO = Path(__file__).resolve().parents[1]


def export_inst3d(run: Path, tag: str):
    vmeta = json.load(open(run / "viewer/meta.json"))
    filt, voxel = vmeta["cloud_filter"], vmeta["voxel"]
    ids_dir = run / "sam31" / tag / "merged" / "ids"
    c2ws = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
    n = len(c2ws)
    owner, owned = chunk_ownership(json.load(open(run / "da3/chunks.json")), n)
    z0 = np.load(run / "da3/results_output/frame_0.npz")
    H, W = z0["depth"].shape
    valid_mask = load_valid_mask(run / "valid_mask.png", W, H)
    out = run / "viewer" / "inst3d" / tag
    out.mkdir(parents=True, exist_ok=True)

    # the viewer points' source (frame, pixel) depends only on the run: computed once, cached in viewer/pcd/src.npz
    src_path = run / "viewer/pcd/src.npz"
    if not src_path.exists():
        src = {}
        for k, (s, e) in enumerate(owned):
            xyz, fr, px = [], [], []
            for i in range(s, e):
                f = np.load(run / f"da3/results_output/frame_{i}.npz")
                keep = cloud_mask(f["depth"], f["conf"], valid_mask, filt["conf_coef"], filt["max_depth"])
                xyz.append(unproject(f["depth"], f["intrinsics"], c2ws[i])[keep])
                px.append(np.flatnonzero(keep)); fr.append(np.full(int(keep.sum()), i))
            sel = voxel_select(np.concatenate(xyz), voxel)
            assert len(sel) == vmeta["chunks"][k]["n_points"], f"chunk {k}: point set differs from viewer/pcd, re-export the viewer"
            src[f"frame_{k}"] = np.concatenate(fr)[sel].astype(np.int32); src[f"pix_{k}"] = np.concatenate(px)[sel].astype(np.int32)
        np.savez(src_path, **src)
    src = np.load(src_path)
    labelled = total = 0
    n_pts, xyz_sum, seen = {}, {}, {}   # per instance id: points, sum of xyz, frames whose mask image contains it
    for k, (s, e) in enumerate(owned):
        frk, pxk = src[f"frame_{k}"], src[f"pix_{k}"]
        ids = np.zeros(len(frk), np.int64)
        for i in range(s, e):
            m = frk == i
            im = np.array(Image.open(ids_dir / f"{i:06d}.png").resize((W, H), Image.NEAREST))
            ids[m] = im.ravel()[pxk[m]]
            for j in np.unique(im[im > 0]):
                seen.setdefault(int(j), []).append(i)
        xyz = np.fromfile(run / f"viewer/pcd/chunk_{k:02d}.xyz", np.float32).reshape(-1, 3)
        assert ids.max() < 2 ** 16
        ids.astype(np.uint16).tofile(out / f"chunk_{k:02d}.ids")
        for j in np.unique(ids[ids > 0]):
            m = ids == j
            n_pts[j] = n_pts.get(j, 0) + int(m.sum()); xyz_sum[j] = xyz_sum.get(j, 0) + xyz[m].sum(0)
        labelled += int((ids > 0).sum()); total += len(ids)
    hexc = lambda j: "#%02x%02x%02x" % tuple(color(j))
    instances = {int(j): {"color": hexc(j), "n_points": n, "n_frames": len(seen.get(j, [])),
                          "first": min(seen.get(j, [-1])), "last": max(seen.get(j, [-1])),
                          "center": [round(float(c), 3) for c in xyz_sum[j] / n]} for j, n in n_pts.items()}
    json.dump(instances, open(out / "instances.json", "w"))
    for old in out.glob("chunk_*.rgb"):   # colors are now computed in the viewer from the ids
        old.unlink()
    json.dump({"labelled_frac": labelled / max(total, 1), "n_points": total, "n_instances": len(instances)},
              open(out / "meta.json", "w"))
    idx_path = run / "viewer" / "inst3d" / "index.json"
    tags = sorted(set(json.load(open(idx_path)) if idx_path.exists() else []) | {tag})
    json.dump(tags, open(idx_path, "w"))
    print(f"inst3d [{tag}]: {total} points ({labelled / max(total, 1) * 100:.0f}% labelled) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="gsa_online")
    args = ap.parse_args()
    export_inst3d(Path(args.output) / args.name, args.tag)
