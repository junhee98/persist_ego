"""A run dir in the DA3 layout whose depth is the ADT GT depth, to look at a point cloud from GT depth in the viewer.

ADT depth (depth_images.vrs, mm, RGB fisheye camera) is resampled exactly like the processed frames: rectified to the
1408 px f=460 linear camera (EgoLifter process_adt_3dgs.py), cropped to frames.json crop_box, rotated 90 deg CW, and
sampled at the DA3 resolution (nearest). Poses, intrinsics, chunks and images come from --src, so the result lines up
with the DA3 runs. Run with an env that has projectaria_tools; then export_viewer.py --name <out> --conf_coef 0.

Writes output/<out>/: frames, valid_mask.png (links to --src), da3/{camera_poses.txt, chunks.json, results_output/
frame_<i>.npz (depth m, conf = 1, intrinsics, image)}.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
from projectaria_tools.core import calibration, data_provider
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
from projectaria_tools.core.stream_id import StreamId

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    src, out = Path(args.output) / args.src, Path(args.output) / args.out
    (out / "da3/results_output").mkdir(parents=True, exist_ok=True)
    for d in ("frames", "valid_mask.png"):
        if not (out / d).exists():
            os.symlink((src / d).resolve(), out / d)
    for f in ("camera_poses.txt", "chunks.json"):
        shutil.copy(src / "da3" / f, out / "da3" / f)
    fj = json.load(open(src / "frames/frames.json"))
    x0, y0, x1, y1 = fj["crop_box"]
    S = np.load(src / "da3/results_output/frame_0.npz")["depth"].shape[0]

    # rectified (linear) pixel of every output pixel: crop, then the 90 deg CW rotation (out[i, j] = crop[h-1-j, i])
    cs = x1 - x0
    i, j = np.meshgrid((np.arange(S) + 0.5) * cs / S - 0.5, (np.arange(S) + 0.5) * cs / S - 0.5, indexing="ij")
    rx, ry = x0 + i, y0 + (cs - 1 - j)
    # rectified pixel -> fisheye pixel of the RGB camera, and the ray length per unit z (for ray distance -> z)
    vrs = data_provider.create_vrs_data_provider(str(args.video))
    src_calib = vrs.get_device_calibration().get_camera_calib("camera-rgb")
    dst_calib = calibration.get_linear_camera_calibration(1408, 1408, 460, "camera-rgb")
    fx = np.full((S, S), -1.0, np.float32); fy = fx.copy()
    for a in range(S):
        for b in range(S):
            ray = dst_calib.unproject_no_checks(np.array([rx[a, b], ry[a, b]]))
            p = src_calib.project(ray)
            if p is not None:
                fx[a, b], fy[a, b] = p
    norm = np.sqrt(((rx - 703.5) / 460) ** 2 + ((ry - 703.5) / 460) ** 2 + 1).astype(np.float32)
    ok = fx >= 0
    fxi, fyi = np.round(fx).astype(int).clip(0, 1407), np.round(fy).astype(int).clip(0, 1407)

    dep = data_provider.create_vrs_data_provider(str(args.depth))
    sid = dep.get_all_streams()[0]
    print("depth stream", sid, dep.get_label_from_stream_id(sid), flush=True)
    n = len(fj["frames"])
    for t, fr in enumerate(fj["frames"]):
        ts = int(fr["timestamp"])
        img, rec = dep.get_image_data_by_time_ns(sid, ts, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
        if abs(rec.capture_timestamp_ns - ts) > 3_000_000:
            print("frame", t, "no depth within 3 ms", flush=True)
        d = img.to_numpy_array().astype(np.float32) / 1000.0           # mm -> m
        D = np.where(ok, d[fyi, fxi], 0)
        if args.ray_distance:
            D = D / norm
        z = np.load(src / f"da3/results_output/frame_{t}.npz")
        np.savez(out / f"da3/results_output/frame_{t}.npz", depth=D.astype(np.float32), conf=np.ones_like(D, np.float32),
                 intrinsics=z["intrinsics"], image=z["image"])
        if t % 100 == 0:
            print(f"frame {t}/{n}: depth {np.percentile(D[D > 0], [5, 50, 95]).round(2) if (D > 0).any() else None}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online")
    ap.add_argument("--out", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--video", default=str(PERSIST_EGO / "dataset/adt/raw/Apartment_release_decoration_skeleton_seq137_M1292/video.vrs"))
    ap.add_argument("--depth", required=True, help="depth_images.vrs of the sequence")
    ap.add_argument("--ray_distance", action="store_true", help="depth is distance along the ray (else z)")
    main(ap.parse_args())
