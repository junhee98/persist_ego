"""A run directory from EgoLifter's processed ADT sequence, without DA3: frames (every --stride-th processed RGB frame,
full 1408 px, rotated upright as run_da3_streaming.prepare_frames), valid_mask.png, da3/camera_poses.txt (transforms.json
poses with the camera axes rotated like the images, relative to the first frame: the convention of the DA3 runs) and
da3/chunks.json (64-frame chunks, for the viewer export)."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_da3_streaming import prepare_frames

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    seq = next((PERSIST_EGO / "dataset").glob(f"*/processed/{args.seq}")); out = Path(args.output) / args.out   # ADT, AEA, ...
    (out / "da3").mkdir(parents=True, exist_ok=True)
    prepare_frames(seq, out, args.stride, False)
    fr = json.load(open(out / "frames/frames.json"))["frames"]
    tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    T = np.array([tf[f["src_image"]]["transform_matrix"] for f in fr])
    T[:, :3, :3] = T[:, :3, :3] @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])   # image rotated cw: x' = -y, y' = x
    np.savetxt(out / "da3/camera_poses.txt", (np.linalg.inv(T[0]) @ T).reshape(len(T), 16))
    n = len(fr); cs = 64
    json.dump({"chunk_size": cs, "overlap": 0, "loop_enable": False, "chunks": [[a, min(a + cs, n)] for a in range(0, n, cs)]},
              open(out / "da3/chunks.json", "w"), indent=1)
    print(f"{n} frames -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    main(ap.parse_args())
