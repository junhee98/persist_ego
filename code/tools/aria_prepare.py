"""An Aria recording (VRS + MPS) in the layout of the processed ADT sequences (EgoLifter's): RGB undistorted to a
1408 x 1408 pinhole with f = 460 (as ADT), images/rgb_<ns>.jpg, rgb_mask.png (valid pixels), transforms.json (per frame
fx fy cx cy w h, image_path, transform_matrix = T_world_camera from the MPS closed-loop trajectory, timestamp); MPS
semidense points linked to <root>/raw/<name>_M0/mps/slam for mps_depth.py.
Runs in the Aria env (projectaria_tools).
usage: aria_prepare.py <vrs> <mps dir with closed_loop_trajectory.csv> <points dir> <root> <name> [--max_frames N] [--start S]"""
import argparse, json, os
from pathlib import Path

import numpy as np
from PIL import Image
from projectaria_tools.core import calibration, data_provider, mps

ap = argparse.ArgumentParser()
ap.add_argument("vrs"); ap.add_argument("traj"); ap.add_argument("points"); ap.add_argument("root"); ap.add_argument("name")
ap.add_argument("--max_frames", type=int, default=3000); ap.add_argument("--start", type=int, default=0)
ap.add_argument("--size", type=int, default=1408); ap.add_argument("--focal", type=float, default=460)
args = ap.parse_args()
out = Path(args.root) / "processed" / args.name; (out / "images").mkdir(parents=True, exist_ok=True)
prov = data_provider.create_vrs_data_provider(args.vrs)
sid = prov.get_stream_id_from_label("camera-rgb")
dev = prov.get_device_calibration(); src = dev.get_camera_calib("camera-rgb")
dst = calibration.get_linear_camera_calibration(args.size, args.size, args.focal, "camera-rgb", src.get_transform_device_camera())
traj = mps.read_closed_loop_trajectory(str(Path(args.traj) / "closed_loop_trajectory.csv"))
tt = np.array([p.tracking_timestamp.total_seconds() * 1e9 for p in traj])
n = prov.get_num_data(sid); rng = range(args.start, min(n, args.start + args.max_frames))
print(f"{n} RGB frames in the VRS, taking {len(rng)}; source camera {src.get_image_size()}")
mask = calibration.distort_by_calibration(np.full((*src.get_image_size()[::-1], 3), 255, np.uint8), dst, src)
Image.fromarray(mask).save(out / "rgb_mask.png")
T_dc = dst.get_transform_device_camera().to_matrix()
frames = []
for i in rng:
    img, rec = prov.get_image_data_by_index(sid, i)
    ns = rec.capture_timestamp_ns
    j = int(np.clip(np.searchsorted(tt, ns), 1, len(tt) - 1)); j = j if abs(tt[j] - ns) < abs(tt[j - 1] - ns) else j - 1
    if abs(tt[j] - ns) > 5e7:                                # no pose within 50 ms
        continue
    T_wc = traj[j].transform_world_device.to_matrix() @ T_dc
    und = calibration.distort_by_calibration(img.to_numpy_array(), dst, src)
    p = f"images/rgb_{ns}.jpg"; Image.fromarray(und).save(out / p, quality=95)
    frames.append({"fx": args.focal, "fy": args.focal, "cx": (args.size - 1) / 2, "cy": (args.size - 1) / 2, "w": args.size,
                   "h": args.size, "image_path": p, "transform_matrix": T_wc.tolist(), "timestamp": int(ns), "camera_name": "rgb"})
json.dump({"camera_model": "pinhole", "frames": frames}, open(out / "transforms.json", "w"))
raw = Path(args.root) / "raw" / f"{args.name}_M0" / "mps" / "slam"; raw.mkdir(parents=True, exist_ok=True)
for f in ("semidense_points.csv.gz", "semidense_observations.csv.gz"):
    if not (raw / f).exists():
        os.symlink(Path(args.points).resolve() / f, raw / f)
if not (raw / "closed_loop_trajectory.csv").exists():
    os.symlink(Path(args.traj).resolve() / "closed_loop_trajectory.csv", raw / "closed_loop_trajectory.csv")
dt = np.diff([f["timestamp"] for f in frames]).mean() / 1e9 if len(frames) > 1 else 0
print(f"{len(frames)} frames ({1 / dt:.1f} fps) -> {out}")
