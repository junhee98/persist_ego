"""OnlineSAM3D v1.33 (unchanged method) on a make_os3d_scene.py manifest, ids exported in our per-frame format.

Runs v1.33's own loop (run_workbook_ours.run_scene minus GT evaluation): SAM 3.1 detector with the manifest's text
vocabulary -> calibrated geometry -> semantic fusion -> A0 incremental mask-to-track association -> at the end its B0
fragment reconnection (finalized_prediction). Ids per frame:
  <tag>        online: each mask's A0 track at the frame it was seen
  <tag>_final  final:  each mask's track after the final B0 reconnection
Masks live on v1.33's depth sample grid (stride 2); each sample paints its 2 x 2 pixel block of the 504 label map.
Run in the os3d env.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

V133 = Path("/root/dev/junhee/onlinesam3d_v133")
sys.path[:0] = [str(V133 / "src"), str(V133 / "scripts")]
from video_3d_segmentation.code_identity import bootstrap_code_cache_environment  # noqa: E402

bootstrap_code_cache_environment(V133)
import run_workbook_ours as R  # noqa: E402

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(a):
    import torch
    from assoc_dyn import save
    run = Path(a.output) / a.name
    scene = json.load(open(run / "os3d/scene/manifest.json"))
    config = json.loads(Path(a.instance_config).read_text())
    front = R.SamFrontend(a.checkpoint, a.sam_repo, resolution=336, class_ids=scene["class_ids"], prompts=scene["class_names"],
                          confidence_threshold=a.confidence, detector_only_vision=True, detector_only_model=True,
                          skip_unused_box_head=True, check_batched_text=False)
    front.sampling_backend = "reference"
    front.mask_class_ids = tuple(scene["instance_class_ids"])
    front.semantic_scores_device = "cuda"
    state = R.OnlineSceneState(scene["class_ids"], scene["instance_class_ids"], config=config,
                               semantic_fusion_backend="cuda-auto", initial_voxel_capacity=1048576)
    from video_3d_segmentation.semantic_readout import semantic_backend
    if semantic_backend() in ("auto", "cuda"):
        from video_3d_segmentation.semantic_readout_cuda import warm_semantic_readout_cuda
        warm_semantic_readout_cuda(len(scene["class_ids"]))
    minv = int(config.get("minimum_mask_voxels", 3))
    W, H = scene["rgb_size"]
    frames, rows_of = [], []           # per frame: label map; label k -> state row index
    t0 = time.time()
    for i, row, (rgb, geo), _ in R.iter_frame_inputs(scene, 1, None, pin_rgb=False,
                                                     semantic_reliability_mode=str(config.get("semantic_reliability_mode", "border_depth"))):
        res = front.infer_from_image_features(front.encode_images([rgb]), [geo])[0]
        state.register_frame(geo)
        state.update_semantic(geo, res["semantic_scores"])
        hard = [{"class_id": m["class_id"], "score": m["score"], "sample_mask": m["sample_mask"],
                 "voxels": R.project_sample_mask_to_voxels(geo, m["sample_mask"])}
                for m in res["masks"] if m["class_id"] in state._object_class_set]
        hard = [h for h in hard if len(h["voxels"])]
        first = len(state.rows)
        state.update_instances(i - 1, [{k: h[k] for k in ("class_id", "score", "voxels")} for h in hard])
        kept = [h for h in hard if len(np.unique(h["voxels"])) >= minv]          # the rows v1.33 appended, in order
        assert len(kept) == len(state.rows) - first, "row mapping"
        lab = np.zeros((H, W), np.uint16); rmap = {}
        py, px = np.asarray(geo.rgb_pixel_y), np.asarray(geo.rgb_pixel_x)
        for j in sorted(range(len(kept)), key=lambda j: -int(kept[j]["sample_mask"].sum())):   # big first, small on top
            s = np.asarray(kept[j]["sample_mask"], bool)
            k = len(rmap) + 1; rmap[k] = first + j
            for dy in (0, 1):
                for dx in (0, 1):
                    lab[np.minimum(py[s] + dy, H - 1), np.minimum(px[s] + dx, W - 1)] = k
        frames.append(lab); rows_of.append(rmap)
        if i % 100 == 0:
            print(f"frame {i}/{scene['frame_count']}: {len(state.rows)} masks, {(time.time() - t0) / i:.2f} s/frame", flush=True)
    online = [dict((k, int(state._assigned_raw[r]) + 1) for k, r in m.items()) for m in rows_of]
    cap = {}
    orig = R.independent_prediction

    def grab(state_, snapshot, assignments=None, **kw):                     # B0 row assignment of the final readout
        cap["a"] = np.asarray(assignments)
        return orig(state_, snapshot, assignments, **kw)
    R.independent_prediction = grab
    R.finalized_prediction(state, scene, scene["frame_count"], config)
    fin = [dict((k, int(cap["a"][r]) + 1) for k, r in m.items()) for m in rows_of]
    info = {"method": "OnlineSAM3D v1.33 (DA3 depth, VLM vocabulary)", "s_per_frame": (time.time() - t0) / len(frames),
            "masks": len(state.rows), "vocabulary": len(scene["class_names"])}
    save(run, a.tag, [(lab, m) for lab, m in zip(frames, online)], [[] for _ in frames], info)
    save(run, a.tag + "_final", [(lab, m) for lab, m in zip(frames, fin)], [[] for _ in frames], info)
    print(f"done {info['s_per_frame']:.2f} s/frame, {len(set(v for m in online for v in m.values()))} online ids, "
          f"{len(set(v for m in fin for v in m.values()))} final ids")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="os3d")
    ap.add_argument("--checkpoint", default="/root/dev/file3/junhee/onlinesam3d/checkpoints/sam31-unified336/sam3.1_multiplex.pt")
    ap.add_argument("--sam-repo", default="/root/dev/junhee/third_party/sam3_v133")
    ap.add_argument("--instance-config", default=str(V133 / "configs/experiments/instance/c4_semantic_gated_export_v1.json"))
    ap.add_argument("--confidence", type=float, default=R.DEFAULT_SAM_CONFIDENCE_THRESHOLD)
    main(ap.parse_args())
