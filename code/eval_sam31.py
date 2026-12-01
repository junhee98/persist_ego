"""Evaluate SAM 3.1 prompt outputs (run_sam31.py) against ADT GT instance masks.

GT masks are cropped/rotated exactly like the frames fed to SAM 3.1 (frames/frames.json). Metrics over sampled frames:
  recall@0.5     share of visible GT instances (area >= --min_area) whose best-matching predicted mask has IoU >= 0.5
  mean best IoU  average over the same GT instances
  precision@0.5  share of predicted masks that match some GT instance with IoU >= 0.5 (walls/floor are not GT
                 instances, so this undercounts correct masks of structure)
  fragmentation  number of distinct predicted tracks (prompt, obj_id) a GT instance is matched to across frames (ideal 1)
  over-merge     number of distinct GT instances a predicted track is matched to across frames (ideal 1)
Categories in --exclude_cats (default: person = the wearer's mocap body, not pixel-aligned with the image; shelter =
the whole room shell "ApartmentEnv", not an object) are left out of
the overall numbers but still listed per category.
"""

import argparse
import collections
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

PERSIST_EGO = Path(__file__).resolve().parents[1]


def load_gt_mask(seq_dir: Path, seg_path: str, crop_box, ds: int):
    """GT instance ids of a frame, cropped, rotated like the frames and subsampled by ds; cached (20x faster) under
    output/_gtcache/<sequence>/."""
    x0, y0, x1, y1 = crop_box
    cache = PERSIST_EGO / "output/_gtcache" / Path(seq_dir).name / f"{Path(seg_path).name.split('.')[0]}_{x0}_{y0}_{x1}_{y1}_{ds}.npz"
    if cache.exists():
        return np.load(cache)["m"]
    m = pickle.load(gzip.open(seq_dir / seg_path))
    m = np.ascontiguousarray(np.rot90(m[y0:y1, x0:x1], k=-1)[::ds, ::ds])  # same CW rotation as the frames
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, m=m)
    return m


def main(args):
    run_dir = Path(args.output) / args.name
    tag_dir = run_dir / "sam31" / args.tag
    fj = json.load(open(run_dir / "frames/frames.json"))
    seq_dir = Path(args.dataset) / fj["seq"]
    tf = {f["image_path"]: f for f in json.load(open(seq_dir / "transforms.json"))["frames"]}
    inst = json.load(open(seq_dir / "instances.json"))

    files = [tag_dir / "merged.pkl.gz"] if args.source == "merged" else sorted((tag_dir / "prompts").glob("*.pkl.gz"))
    preds = [pickle.load(gzip.open(p)) for p in files]
    print(f"{len(preds)} prompts: {[r['prompt'] for r in preds]}")

    ds, n = args.downsample, len(fj["frames"])
    hits, ious, motion = [], [], []
    cat_hits = collections.defaultdict(list)
    tracks_per_gt = collections.defaultdict(set)
    gt_per_track = collections.defaultdict(set)
    n_pred = n_pred_match = 0
    for i in range(0, n, args.frame_step):
        gt = load_gt_mask(seq_dir, tf[fj["frames"][i]["src_image"]]["segmentation_path"], fj["crop_box"], ds)
        ids, area = np.unique(gt, return_counts=True)
        gt_ids = [int(g) for g, a in zip(ids, area) if str(int(g)) in inst and a * ds * ds >= args.min_area]
        dets = [(r["prompt"], d["obj_id"], mask_utils.decode(d["rle"])[::ds, ::ds].astype(bool))
                for r in preds for d in r["frames"].get(i, [])]
        n_pred += len(dets)
        if not gt_ids:
            continue
        G = np.stack([(gt == g).ravel() for g in gt_ids]).astype(np.float32)
        if dets:
            P = np.stack([d[2].ravel() for d in dets]).astype(np.float32)
            inter = G @ P.T
            iou = inter / (G.sum(1, keepdims=True) + P.sum(1)[None] - inter + 1e-6)
            n_pred_match += int((iou.max(0) >= 0.5).sum())
        else:
            iou = np.zeros((len(gt_ids), 1))
        for k, g in enumerate(gt_ids):
            j, best = int(iou[k].argmax()), float(iou[k].max())
            hit = best >= 0.5
            cat_hits[inst[str(g)]["category"]].append(hit)
            if inst[str(g)]["category"] in args.exclude_cats:
                continue
            hits.append(hit); ious.append(best); motion.append(inst[str(g)]["motion_type"])
            if hit:
                tracks_per_gt[g].add(dets[j][:2])
                gt_per_track[dets[j][:2]].add(g)

    hits, ious, motion = np.array(hits), np.array(ious), np.array(motion)
    frag = [len(v) for v in tracks_per_gt.values()]
    res = {
        "tag": args.tag, "source": args.source, "n_prompts": len(preds), "frames_evaluated": len(range(0, n, args.frame_step)),
        "recall@0.5": float(hits.mean()), "mean_best_iou": float(ious.mean()),
        "recall@0.5_static": float(hits[motion == "static"].mean()),
        "recall@0.5_dynamic": float(hits[motion == "dynamic"].mean()) if (motion == "dynamic").any() else None,
        "precision@0.5": n_pred_match / max(n_pred, 1), "pred_masks_per_frame": n_pred / len(range(0, n, args.frame_step)),
        "gt_instances_matched": len(tracks_per_gt), "fragmentation_mean": float(np.mean(frag)) if frag else None,
        "overmerge_mean": float(np.mean([len(v) for v in gt_per_track.values()])) if gt_per_track else None,
        "overmerged_tracks": int(sum(len(v) > 1 for v in gt_per_track.values())),
        "matched_tracks": len(gt_per_track),
        "per_category_recall": {c: [float(np.mean(h)), len(h)] for c, h in sorted(cat_hits.items(), key=lambda x: -len(x[1]))},
    }
    json.dump(res, open(tag_dir / f"eval_{args.source}.json", "w"), indent=1)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "per_category_recall"}, indent=1))
    print("per-category recall (top by #GT occurrences):")
    for c, (r, cnt) in list(res["per_category_recall"].items())[:args.top_cats]:
        print(f"  {c:32s} {r:.2f}  (n={cnt})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop")
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frame_step", type=int, default=5)
    ap.add_argument("--downsample", type=int, default=2, help="evaluate IoU at 1/ds resolution")
    ap.add_argument("--min_area", type=int, default=1000, help="min GT instance area (px, full crop resolution)")
    ap.add_argument("--top_cats", type=int, default=25)
    ap.add_argument("--exclude_cats", nargs="*", default=["person", "shelter"])
    ap.add_argument("--source", choices=["prompts", "merged"], default="prompts",
                    help="raw per-prompt tracks, or merge_sam31.py output (persistent instance ids)")
    main(ap.parse_args())
