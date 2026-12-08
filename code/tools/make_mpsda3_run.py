"""Run <q>_crop_mpsda3: the centre-crop frames of <q>_crop_gtpose with its DA3 depth aligned to each frame's MPS points
(mps_align.align); poses, chunks, valid mask as the source; full frames of <q>_mps linked as full_frames/ (SAM input).
Without MPS points (Ego-Exo4D ships none) the depth is DA3's own (conditioned on the MPS poses, so near metric).
With --full: <q>_full_gtpose -> <q>_full_mpsda3 (the full frames; no full_frames/ link needed).
usage: make_mpsda3_run.py <q> [--full]"""
import json, os, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mps_align import align

q = sys.argv[1]; kind = "full" if "--full" in sys.argv else "crop"; O = Path(__file__).resolve().parents[2] / "output"
src, mps, dst = O / f"{q}_{kind}_gtpose", O / f"{q}_mps", O / f"{q}_{kind}_mpsda3"
(dst / "da3/results_output").mkdir(parents=True, exist_ok=True)
P = np.loadtxt(src / "da3/camera_poses.txt").reshape(-1, 4, 4); has_mps = (mps / "da3/mps_points").exists()
if has_mps:
    Pm = np.loadtxt(mps / "da3/camera_poses.txt").reshape(-1, 4, 4)
    assert len(P) == len(Pm) and np.abs(P - Pm).max() < 1e-6
    a = json.load(open(src / "frames/frames.json"))["frames"]; b = json.load(open(mps / "frames/frames.json"))["frames"]
    assert all(x["src_image"] == y["src_image"] for x, y in zip(a, b))
for f in ("frames", "full_frames"):
    if not (dst / f).exists() and (f == "frames" or (has_mps and kind == "crop")):
        os.symlink(src / "frames" if f == "frames" else mps / "frames", dst / f)
shutil.copy(src / "valid_mask.png", dst); shutil.copy(src / "da3/camera_poses.txt", dst / "da3"); shutil.copy(src / "da3/chunks.json", dst / "da3")
used = []
for t in range(len(P)):
    z = dict(np.load(src / f"da3/results_output/frame_{t}.npz")); K = z["intrinsics"].astype(np.float64)
    if has_mps:
        p = np.load(mps / f"da3/mps_points/frame_{t}.npz"); xc = (np.c_[p["xyz"], np.ones(len(p["xyz"]))] @ np.linalg.inv(P[t]).T)[:, :3]
        D, n = align(z["depth"].astype(np.float64), K, xc, np.ones(z["depth"].shape, bool), 25 * K[0, 0] / 164.66)
        z["depth"] = D.astype(np.float32); used.append(n)
    np.savez_compressed(dst / f"da3/results_output/frame_{t}.npz", **z)
json.dump({"source": src.name, "aligned_to": mps.name if has_mps else None, "mps_points_used_median": float(np.median(used)) if used else 0},
          open(dst / "da3/run.json", "w"))
print(f"{len(P)} frames -> {dst}; " + (f"MPS points per frame median {np.median(used):.0f}, min {min(used)}" if used else "no MPS points: DA3's own depth"))
