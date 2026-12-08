"""Convert DA3-Streaming outputs into web-viewer assets.

Reads  output/<name>/da3/{camera_poses.txt, chunks.json, results_output/frame_*.npz}, frames/frames.json, valid_mask.png
Writes output/<name>/viewer/
  meta.json                 per-frame pose (c2w, OpenCV), intrinsics, chunk id, depth range; chunk list
  images/%06d.jpg           DA3-processed RGB
  depth/%06d.png            colorized depth (turbo, per-frame 2-98 percentile range, invalid = black)
  depth_ds.bin              uint16 depth in mm, [N, h, w] at 1/stride resolution (0 = invalid), for current-frame points
  pcd/chunk_%02d.{xyz,rgb}  voxel-downsampled point cloud per chunk (float32 xyz / uint8 rgb), world frame, points
                            ordered by the frame that first observed them; meta chunks[k].counts[j] = points first seen
                            at frames <= owned_start + j (viewer "grow"). export_inst3d.py rebuilds the same points.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

PERSIST_EGO = Path(__file__).resolve().parents[1]


# working resolution (px) of depth, masks and linking: DA3 runs 504; set PERSIST_S for others (e.g. MPS runs at 704)
S = int(__import__("os").environ.get("PERSIST_S", 504))

def load_valid_mask(path: Path, w: int, h: int):
    # mask edge is soft, keep only fully-valid pixels
    return np.array(Image.open(path).resize((w, h), Image.NEAREST)) >= 254


def unproject(depth, K, c2w):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) * depth[..., None]
    return cam @ c2w[:3, :3].T + c2w[:3, 3]


def cloud_mask(depth, conf, valid_mask, conf_coef, max_depth):
    """Pixels that go into the point cloud. conf_coef: DA3-Streaming's rule (conf > frame mean * coef); being
    frame-relative it also drops far but valid geometry (rooms behind a nearby door frame, floors, ceilings); 0 = off."""
    valid = valid_mask & (depth > 0)
    if max_depth:
        valid &= depth < max_depth
    return valid & (conf > conf[valid].mean() * conf_coef) if conf_coef > 0 else valid


def voxel_select(xyz, voxel):
    """Index of the first point in every voxel, in input order (points are appended frame by frame)."""
    ijk = np.floor(xyz / voxel).astype(np.int64) + (1 << 20)      # one int64 key per voxel (+-1M voxels per axis):
    keys = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]       # 1-D unique, much faster than unique(axis=0)
    _, idx = np.unique(keys, return_index=True)
    return np.sort(idx)


def chunk_ownership(chunk_info, n):
    """results_output/ holds each frame once: chunk k owns [start, end - overlap), the last chunk owns [start, end)."""
    chunks, overlap = chunk_info["chunks"], chunk_info["overlap"]
    owner, owned = np.zeros(n, dtype=int), []
    for k, (s, e) in enumerate(chunks):
        e_own = e if k == len(chunks) - 1 else e - overlap
        owner[s:e_own] = k
        owned.append((s, e_own))
    return owner, owned


def main(args):
    out = Path(args.output) / args.name
    da3, vdir = out / "da3", out / "viewer"
    for d in ("images", "depth", "pcd"):
        (vdir / d).mkdir(parents=True, exist_ok=True)

    frames_json = json.load(open(out / "frames/frames.json"))
    frames_meta = frames_json["frames"]
    chunk_info = json.load(open(da3 / "chunks.json"))
    c2ws = np.loadtxt(da3 / "camera_poses.txt").reshape(-1, 4, 4)
    n = len(c2ws)
    overlap, chunks = chunk_info["overlap"], chunk_info["chunks"]

    owner, owned = chunk_ownership(chunk_info, n)

    first = np.load(da3 / "results_output/frame_0.npz")
    H, W = first["depth"].shape
    valid_mask = load_valid_mask(out / "valid_mask.png", W, H)
    gt = frames_json["K"]  # GT pinhole intrinsics of the frames fed to DA3, rescaled to DA3's processed size
    gt_K = [gt["fx"] * W / gt["w"], gt["fy"] * H / gt["h"], (gt["cx"] + 0.5) * W / gt["w"] - 0.5,
            (gt["cy"] + 0.5) * H / gt["h"] - 0.5]
    ds = args.depth_stride
    depth_ds = np.zeros((n, H // ds, W // ds), dtype=np.uint16)
    turbo = matplotlib.colormaps["turbo"]

    frames_out, chunk_pts = [], [[] for _ in chunks]
    for i in range(n):
        f = np.load(da3 / f"results_output/frame_{i}.npz")
        depth, conf, K, img = f["depth"], f["conf"], f["intrinsics"], f["image"]
        valid = valid_mask & (depth > 0)
        if args.max_depth:
            valid &= depth < args.max_depth

        Image.fromarray(img).save(vdir / f"images/{i:06d}.jpg", quality=90)
        lo, hi = np.percentile(depth[valid], [2, 98]) if valid.any() else (0.0, 1.0)
        rgb = (turbo(np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1))[..., :3] * 255).astype(np.uint8)
        rgb[~valid] = 0
        Image.fromarray(rgb).save(vdir / f"depth/{i:06d}.png")

        d = np.where(valid, depth, 0)[: H // ds * ds : ds, : W // ds * ds : ds]
        depth_ds[i] = np.clip(np.round(d * 1000), 0, 65535).astype(np.uint16)

        keep = cloud_mask(depth, conf, valid_mask, args.conf_coef, args.max_depth)
        chunk_pts[owner[i]].append((unproject(depth, K, c2ws[i])[keep], img[keep], np.full(keep.sum(), i, np.int32)))

        frames_out.append({
            "c2w": c2ws[i].flatten().round(6).tolist(),
            "K": [float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])],
            "chunk": int(owner[i]),
            "depth_range": [round(float(lo), 3), round(float(hi), 3)],
            "timestamp": frames_meta[i]["timestamp"],
            "src_image": frames_meta[i]["src_image"],
        })
        if i % 100 == 0:
            print(f"frame {i}/{n}")

    depth_ds.tofile(vdir / "depth_ds.bin")

    chunks_out = []
    for k, pts in enumerate(chunk_pts):
        xyz = np.concatenate([p[0] for p in pts])
        sel = voxel_select(xyz, args.voxel)
        xyz = xyz[sel].astype(np.float32)
        rgb = np.concatenate([p[1] for p in pts])[sel].astype(np.uint8)
        frm = np.concatenate([p[2] for p in pts])[sel]
        xyz.tofile(vdir / f"pcd/chunk_{k:02d}.xyz")
        rgb.tofile(vdir / f"pcd/chunk_{k:02d}.rgb")
        counts = np.searchsorted(frm, np.arange(*owned[k]), side="right").tolist()
        chunks_out.append({"id": k, "range": chunks[k], "owned": list(owned[k]), "n_points": len(xyz), "counts": counts})
        print(f"chunk {k}: frames {owned[k]}, {len(xyz)} points")

    json.dump({
        "seq": args.name, "n_frames": n, "image_size": [W, H], "gt_K": [round(v, 3) for v in gt_K],
        "depth_ds": {"stride": ds, "size": [W // ds, H // ds], "scale": 0.001},
        "voxel": args.voxel, "cloud_filter": {"conf_coef": args.conf_coef, "max_depth": args.max_depth},
        "chunk_size": chunk_info["chunk_size"], "overlap": overlap,
        "loop_enable": chunk_info["loop_enable"], "chunks": chunks_out, "frames": frames_out,
    }, open(vdir / "meta.json", "w"))
    print("wrote", vdir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137", help="output/<name> run dir")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--depth_stride", type=int, default=4)
    ap.add_argument("--max_depth", type=float, default=0, help="drop depth >= this (m); 0 = no limit")
    ap.add_argument("--conf_coef", type=float, default=0.75, help="keep conf > frame mean * coef; 0 = no confidence filter")
    ap.add_argument("--voxel", type=float, default=0.02, help="voxel size (m) for point cloud downsampling")
    main(ap.parse_args())
