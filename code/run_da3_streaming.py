"""Run DA3-Streaming (chunked DA3 inference + Sim(3) chunk stitching + loop closure) on one ADT sequence.

Outputs go to persist_ego/output/<name>/ (name = seq, or seq_crop with --crop):
  frames/            upright (rotated) input frames fed to DA3, plus frames.json (source mapping, GT intrinsics)
  valid_mask.png     valid-pixel mask in the same frame as frames/
  da3/               DA3-Streaming outputs (camera_poses.txt, intrinsic.txt, results_output/, pcd/, chunks.json)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

PERSIST_EGO = Path(__file__).resolve().parents[1]
DA3_STREAMING_DIR = Path("/root/dev/junhee/third_party/Depth-Anything-3/da3_streaming")
DA3_REPO = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"


def largest_valid_square(mask: np.ndarray) -> int:
    """Side of the largest centered square fully inside the valid (fisheye-covered) region."""
    h, w = mask.shape
    return max(s for s in range(2, min(h, w) + 1, 2)
               if mask[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2].all())


def prepare_frames(seq_dir: Path, out_dir: Path, stride: int, crop: bool):
    """Subsample frames and rotate them upright (Aria RGB is stored rotated 90 deg CCW).

    With crop, keep only the largest centered square inside the black-bordered circle. The images are already
    rectified pinhole, so a centered crop is the same camera with a smaller FOV (only cx, cy shift).
    """
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    tf = json.load(open(seq_dir / "transforms.json"))
    frames = tf["frames"][::stride]
    mask = Image.open(seq_dir / "rgb_mask.png").convert("L")
    w, h = mask.size
    box = (0, 0, w, h)
    if crop:
        s = largest_valid_square(np.array(mask) >= 254)
        box = ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)

    def prep(im):
        return im.crop(box).transpose(Image.Transpose.ROTATE_270)

    prep(mask).save(out_dir / "valid_mask.png")
    meta = []
    for i, f in enumerate(frames):
        dst = frames_dir / f"{i:06d}.jpg"
        if not dst.exists():
            prep(Image.open(seq_dir / f["image_path"])).save(dst, quality=95)
        meta.append({"idx": i, "src_image": f["image_path"], "timestamp": f["timestamp"]})
    # GT pinhole intrinsics after crop + rotation (square & centered, so fx/fy and cx/cy stay paired)
    f0 = frames[0]
    K = {"fx": f0["fx"], "fy": f0["fy"], "cx": f0["cx"] - box[0], "cy": f0["cy"] - box[1],
         "w": box[2] - box[0], "h": box[3] - box[1]}
    json.dump({"seq": seq_dir.name, "stride": stride, "rotation": "cw90", "crop_box": box, "K": K, "frames": meta},
              open(frames_dir / "frames.json", "w"), indent=1)
    print(f"prepared {len(frames)} frames ({K['w']}x{K['h']}) -> {frames_dir}")


def run_streaming(frames_dir: Path, out_dir: Path, chunk_size: int, overlap: int, loop: bool):
    sys.path.insert(0, str(DA3_STREAMING_DIR))
    from da3_streaming import DA3_Streaming
    from loop_utils.config_utils import load_config
    from loop_utils.sim3utils import merge_ply_files

    config = load_config(str(DA3_STREAMING_DIR / "configs/base_config.yaml"))
    config["Weights"]["DA3"] = hf_hub_download(DA3_REPO, "model.safetensors")
    config["Weights"]["DA3_CONFIG"] = hf_hub_download(DA3_REPO, "config.json")
    config["Weights"]["SALAD"] = str(DA3_STREAMING_DIR / "weights/dino_salad.ckpt")
    config["Model"]["chunk_size"] = chunk_size
    config["Model"]["overlap"] = overlap
    config["Model"]["loop_enable"] = loop

    out_dir.mkdir(parents=True, exist_ok=True)
    streamer = DA3_Streaming(str(frames_dir), str(out_dir), config)
    streamer.run()
    # results_output/ keeps each frame once: frames [start, end - overlap) come from chunk k (last chunk keeps all)
    chunks = [list(map(int, c)) for c in streamer.chunk_indices]
    json.dump({"chunk_size": chunk_size, "overlap": overlap, "loop_enable": loop, "chunks": chunks},
              open(out_dir / "chunks.json", "w"), indent=1)
    streamer.close()
    merge_ply_files(str(out_dir / "pcd"), str(out_dir / "pcd/combined_pcd.ply"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="Apartment_release_decoration_skeleton_seq137")
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--stride", type=int, default=3, help="frame subsampling (ADT RGB is 30fps)")
    ap.add_argument("--chunk_size", type=int, default=64, help="64 peaks at ~21GB on a 24GB RTX 3090")
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--no_loop", action="store_true")
    ap.add_argument("--crop", action="store_true", help="crop to the largest square inside the valid circle")
    args = ap.parse_args()

    out = Path(args.output) / (args.seq + ("_crop" if args.crop else ""))
    prepare_frames(Path(args.dataset) / args.seq, out, args.stride, args.crop)
    # DA3-Streaming globs *.jpg in the image dir; frames.json is ignored
    run_streaming(out / "frames", out / "da3", args.chunk_size, args.overlap, not args.no_loop)
