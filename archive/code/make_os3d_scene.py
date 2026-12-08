"""Our run (DA3 depth + GT poses + VLM nouns) -> an OnlineSAM3D v1.33 scene manifest (workbook_scene_input_v1).

Writes output/<name>/os3d/scene/{color,depth}/<t>.{jpg,png} and manifest.json:
  color   frames/<t>.jpg resized to the depth grid (504 x 504), so the color and depth intrinsics are the same
  depth   da3/results_output/frame_<t>.npz depth in mm (uint16), 0 outside the valid (vignette) mask
  pose    camera-to-world (OpenCV axes, as ScanNet); per-frame intrinsics (DA3 gives one per frame)
  classes the VLM describer's nouns over the whole sequence (ponytail: a scene-wide vocabulary uses later frames' nouns;
          make it causal if that matters); wall / floor / ceiling are semantic-only (not instances)
No GT enters the manifest (no evaluator reference: run with run_os3d.py, which never opens one).
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sam_points_assoc import Voxels

PERSIST_EGO = Path(__file__).resolve().parents[1]
STRUCTURE = {"wall", "floor", "ceiling"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(args):
    run = Path(args.output) / args.name
    out = run / "os3d" / "scene"
    (out / "color").mkdir(parents=True, exist_ok=True); (out / "depth").mkdir(exist_ok=True)
    desc = json.load(open(args.describer or run / "describer/qwen35_9b.json"))
    nouns = sorted({n for k, v in desc.items() if not k.startswith("_") for n in v})
    c2w = Voxels(run, 0.03).c2w
    valid = np.array(Image.open(run / "valid_mask.png")) > 0
    frames = []
    for t in range(len(c2w)):
        z = np.load(run / f"da3/results_output/frame_{t}.npz")
        D, K = z["depth"].astype(np.float64), z["intrinsics"].astype(np.float64)
        h, w = D.shape
        vm = np.array(Image.fromarray(valid).resize((w, h), Image.NEAREST)) if valid.shape != D.shape else valid
        mm = np.where(vm & np.isfinite(D) & (D > 0), np.round(D * 1000), 0).clip(0, 65535).astype(np.uint16)
        cp, dp = out / "color" / f"{t}.jpg", out / "depth" / f"{t}.png"
        Image.open(run / f"frames/{t:06d}.jpg").convert("RGB").resize((w, h), Image.BILINEAR).save(cp, quality=95, subsampling=0)
        Image.fromarray(mm).save(dp)
        frames.append({"source_frame_id": t, "source_resolution": [w, h],
                       "prediction_input": {"color_path": str(cp), "depth_path": str(dp), "pose_camera_to_world": c2w[t].tolist(),
                                            "depth_scale_m": 0.001, "depth_intrinsic_matrix": K.tolist(),
                                            "color_intrinsic_matrix": K.tolist(), "color_sha256": sha(cp), "depth_sha256": sha(dp)}})
    K0 = frames[0]["prediction_input"]["depth_intrinsic_matrix"]
    ids = list(range(1, len(nouns) + 1))
    manifest = {"schema_version": "workbook_scene_input_v1", "scene_id": args.name, "dataset": "adt_da3",
                "frame_count": len(frames), "stride": 1, "rgb_size": [w, h], "depth_size": [w, h],
                "intrinsic_matrix": K0, "color_intrinsic": K0, "class_ids": ids, "class_names": nouns,
                "instance_class_ids": [i for i, n in zip(ids, nouns) if n not in STRUCTURE],
                "frames": frames, "excluded_frames": [], "prefix_frame_counts": {"p100": len(frames)},
                "vocabulary_source": str(args.describer or run / "describer/qwen35_9b.json")}
    json.dump(manifest, open(out / "manifest.json", "w"))
    print(f"{len(frames)} frames, {len(nouns)} nouns ({len(manifest['instance_class_ids'])} instance classes) -> {out}/manifest.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--describer", default=None, help="describer json (default: <run>/describer/qwen35_9b.json)")
    main(ap.parse_args())
