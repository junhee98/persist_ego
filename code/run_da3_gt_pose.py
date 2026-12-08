"""Run DA3 conditioned on ADT GT camera poses + intrinsics (cropped frames, or --full frames), so depth comes out in GT
metric scale.

All chunks share the GT world frame, so no chunk stitching is needed (chunks don't overlap). The world is
re-expressed relative to the first frame's camera, matching the DA3-Streaming runs in the viewer.

Outputs go to persist_ego/output/<seq>_crop_gtpose/ in the same layout as run_da3_streaming.py, so
export_viewer.py works unchanged.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from depth_anything_3.api import DepthAnything3

from run_da3_streaming import DA3_REPO, PERSIST_EGO, prepare_frames

# frames are rotated 90 deg CW (x' = -y, y' = x), so GT camera axes rotate the same way: c2w_new = c2w_old @ ROT90^T
ROT90 = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)


def load_gt(seq_dir: Path, frames_json: dict):
    tf = {f["image_path"]: f for f in json.load(open(seq_dir / "transforms.json"))["frames"]}
    c2w = np.array([tf[f["src_image"]]["transform_matrix"] for f in frames_json["frames"]]) @ ROT90.T
    c2w = np.linalg.inv(c2w[0]) @ c2w  # world = first camera
    k = frames_json["K"]
    assert k["w"] == k["h"] and k["cx"] == k["cy"], "rotation keeps K only for a square, centered crop"
    K = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], dtype=np.float32)
    return c2w, K


def main(args):
    seq_dir = Path(args.dataset) / args.seq
    out = Path(args.output) / f"{args.seq}_{'full' if args.full else 'crop'}_gtpose"
    prepare_frames(seq_dir, out, args.stride, crop=not args.full)
    frames_json = json.load(open(out / "frames/frames.json"))
    c2w, K = load_gt(seq_dir, frames_json)
    n = len(c2w)
    paths = [str(out / f"frames/{i:06d}.jpg") for i in range(n)]

    da3 = out / "da3"
    (da3 / "results_output").mkdir(parents=True, exist_ok=True)
    np.savetxt(da3 / "camera_poses.txt", c2w.reshape(n, 16))
    chunks = [(s, min(s + args.chunk_size, n)) for s in range(0, n, args.chunk_size)]
    json.dump({"chunk_size": args.chunk_size, "overlap": 0, "loop_enable": False, "chunks": chunks},
              open(da3 / "chunks.json", "w"), indent=1)

    model = DepthAnything3.from_pretrained(DA3_REPO).to("cuda").eval()
    for k, (s, e) in enumerate(chunks):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.inference(paths[s:e], extrinsics=np.linalg.inv(c2w[s:e]).astype(np.float32),
                                   intrinsics=np.repeat(K[None], e - s, 0), align_to_input_ext_scale=True)
        conf = pred.conf - 1.0  # same offset DA3-Streaming applies, so export's confidence rule matches
        for j, i in enumerate(range(s, e)):
            np.savez_compressed(da3 / f"results_output/frame_{i}.npz", image=pred.processed_images[j],
                                depth=np.squeeze(pred.depth[j]), conf=conf[j], intrinsics=pred.intrinsics[j])
        print(f"chunk {k + 1}/{len(chunks)} frames [{s}, {e}) done, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="Apartment_release_decoration_skeleton_seq137")
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--chunk_size", type=int, default=64)
    ap.add_argument("--full", action="store_true", help="the full processed frames (out <seq>_full_gtpose), not the centre crop")
    main(ap.parse_args())
