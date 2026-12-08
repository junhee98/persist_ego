"""An Ego-Exo4D take's Aria RGB in the layout of the processed ADT sequences (see aria_prepare.py): frames of
frame_aligned_videos/aria01_214-1.mp4, device time from the capture's timesync.csv, poses from the take's MPS
closed-loop trajectory, camera from the take's VRS (factory calibration, rescaled from 2880 to the video's 1408 px); the
video is stored upright, so it is turned back to the sensor's orientation before undistorting to 1408 x 1408, f = 460.
Ego-Exo4D ships no semidense points, so no raw/ MPS points (the run then keeps DA3's own scale).
Runs in the Aria env (projectaria_tools).
usage: egoexo_prepare.py <egoexo4d root> <take name> <out root> [--max_frames N] [--every k]"""
import argparse, csv, json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from projectaria_tools.core import calibration, mps

ap = argparse.ArgumentParser()
ap.add_argument("ee"); ap.add_argument("take"); ap.add_argument("root")
ap.add_argument("--max_frames", type=int, default=3000); ap.add_argument("--every", type=int, default=1)
ap.add_argument("--size", type=int, default=1408); ap.add_argument("--focal", type=float, default=460)
args = ap.parse_args()
ee = Path(args.ee); tk = next(x for x in json.load(open(ee / "takes.json")) if x["take_name"] == args.take)
td = ee / tk["root_dir"]; cap = ee / "captures" / tk["take_name"].rsplit("_", 1)[0]
name = f"EE_{args.take}"; out = Path(args.root) / "processed" / name; (out / "images").mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(cap / "timesync.csv")))[tk["timesync_start_idx"]:tk["timesync_end_idx"]]
col = "aria01_214-1_capture_timestamp_ns"
from projectaria_tools.core import data_provider                      # the factory calibration of the take's VRS (no images)
dev = data_provider.create_vrs_data_provider(str(td / "aria01_noimagestreams.vrs")).get_device_calibration()
src = dev.get_camera_calib("camera-rgb")                # the calibration is for 2880 px, the video is 1408 px
src = src.rescale(np.array([1408, 1408]), 1408 / src.get_image_size()[0])
dst = calibration.get_linear_camera_calibration(args.size, args.size, args.focal, "camera-rgb", src.get_transform_device_camera())
traj = mps.read_closed_loop_trajectory(str(td / "trajectory/closed_loop_trajectory.csv"))
tt = np.array([p.tracking_timestamp.total_seconds() * 1e9 for p in traj])
mask = calibration.distort_by_calibration(np.full((*src.get_image_size()[::-1], 3), 255, np.uint8), dst, src)
Image.fromarray(mask).save(out / "rgb_mask.png")
T_dc = dst.get_transform_device_camera().to_matrix()
vid = cv2.VideoCapture(str(td / "frame_aligned_videos/aria01_214-1.mp4")); frames = []; i = -1
while len(frames) < args.max_frames:
    ok, im = vid.read(); i += 1
    if not ok or i >= len(rows):
        break
    if i % args.every or not rows[i][col]:
        continue
    ns = int(float(rows[i][col]))
    j = int(np.clip(np.searchsorted(tt, ns), 1, len(tt) - 1)); j = j if abs(tt[j] - ns) < abs(tt[j - 1] - ns) else j - 1
    if abs(tt[j] - ns) > 5e7:
        continue
    T_wc = traj[j].transform_world_device.to_matrix() @ T_dc
    raw = cv2.rotate(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), cv2.ROTATE_90_COUNTERCLOCKWISE)   # the video is upright, the sensor not
    und = calibration.distort_by_calibration(np.ascontiguousarray(raw), dst, src)
    p = f"images/rgb_{ns}.jpg"; Image.fromarray(und).save(out / p, quality=95)
    frames.append({"fx": args.focal, "fy": args.focal, "cx": (args.size - 1) / 2, "cy": (args.size - 1) / 2, "w": args.size,
                   "h": args.size, "image_path": p, "transform_matrix": T_wc.tolist(), "timestamp": ns, "camera_name": "rgb"})
json.dump({"camera_model": "pinhole", "frames": frames, "source": f"Ego-Exo4D {args.take}"}, open(out / "transforms.json", "w"))
print(f"{len(frames)} frames -> {out}")
