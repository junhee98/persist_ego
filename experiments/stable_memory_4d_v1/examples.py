"""Select GT-aligned illustrations and export full evaluation tables."""
import json
import colorsys
from pathlib import Path
import cv2
import numpy as np
from eval_sam31 import load_gt_mask

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def examples(run, number, target):
    inp = BASE / "output" / run.name
    records = json.loads((run / "sam31/stable_write/merged/states.json").read_text())
    frames = json.loads((run / "frames/frames.json").read_text())
    seq = BASE / "dataset/adt/processed" / frames["seq"]
    tf = {r["image_path"]: r for r in json.loads((seq / "transforms.json").read_text())["frames"]}
    ids = json.loads((seq / "instances.json").read_text())
    gid = int(next(k for k, v in ids.items() if v["instance_name"] == target))

    def load(t):
        gt = load_gt_mask(
            seq, tf[frames["frames"][t]["src_image"]]["segmentation_path"], frames["crop_box"], 2
        )
        idx = (np.arange(504) * gt.shape[0] // 504).clip(0, gt.shape[0] - 1)
        region = gt[np.ix_(idx, idx)] == gid
        with np.load(run / f"sam_points/sam_v3/frame_{t:06d}.npz") as z:
            lab = z["label"]
        return region, lab

    rows = []
    for t, obs in enumerate(records):
        region, lab = load(t)
        if region.sum() < 200:
            continue
        values, counts = np.unique(lab[region], return_counts=True)
        candidates = []
        for k, n in zip(values, counts):
            if str(k) in obs:
                iou = n / (region.sum() + (lab == k).sum() - n)
                candidates.append((iou, int(k)))
        if not candidates:
            continue
        iou, k = max(candidates)
        if iou < 0.50:
            continue
        oid, how, write, clear, res = obs[str(k)]
        if oid:
            rows.append(dict(t=t, k=k, id=oid, how=how, write=write, r=res, iou=round(iou, 2)))
    # For illustration, select consecutive high-IoU observations where the same GT
    # keeps an ID across a change in write policy, or acquires a different ID.
    # Show every frame, with empty frames left grey; thin lower band marks map writes.
    timeline = np.full((32, len(records), 3), 230, np.uint8)
    for row in rows:
        rgb = colorsys.hsv_to_rgb((row["id"] * 0.618034) % 1, 0.72, 0.78)
        bgr = tuple(int(255 * v) for v in reversed(rgb))
        timeline[:22, row["t"]] = bgr
        if row["write"]:
            timeline[25:, row["t"]] = (82, 134, 21)
    timeline_name = f"timeline_{number}.png"
    cv2.imwrite(str(FIG / timeline_name), timeline)
    choices = []
    for i, a in enumerate(rows):
        for b in rows[i + 1 : i + 65]:
            gap = b["t"] - a["t"]
            if gap > 90:
                break
            success = a["id"] == b["id"] and a["write"] != b["write"]
            failure = a["id"] != b["id"]
            if (number == 136 and success) or (number == 137 and failure):
                score = min(a["iou"], b["iou"]) + 0.1 * (a["how"] != b["how"]) - gap * 0.002
                if number == 136:
                    score += 0.2 * (max(a["r"] or 0, b["r"] or 0) >= 5)
                choices.append((score, i, rows.index(b)))
    if not choices:
        return {"target": target, "examples": []}
    _, i, j = max(choices)
    picked = [rows[i], rows[j]]
    for rec in picked:
        t = rec["t"]
        gt, lab = load(t)
        rgb = cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg")), (504, 504))
        mask = lab == rec["k"]
        ref = cv2.imread(str(inp / f"sam31/lean2_np/merged/ids/{t:06d}.png"), -1)
        ref = cv2.resize(ref, (504, 504), interpolation=cv2.INTER_NEAREST)
        pos = ref[gt]
        pos = pos[pos > 0]
        rec["baseline"] = int(np.bincount(pos).argmax()) if len(pos) > 0.3 * gt.sum() else 0
        rgb[mask] = np.uint8(0.70 * rgb[mask] + 0.30 * np.array([28, 200, 100]))
        for m, c in [(mask, (50, 220, 110)), (gt, (0, 198, 255))]:
            cc, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, cc, -1, c, 2)
        fname = f"{number}_{t}.jpg"
        cv2.imwrite(str(FIG / fname), rgb)
        rec["image"] = fname
    return {
        "target": target,
        "examples": picked,
        "timeline": timeline_name,
        "matched_frames": len(rows),
        "unique_ids": len({r["id"] for r in rows}),
    }


results = {}
for run in sorted((ROOT / "output").iterdir()):
    num = 136 if "seq136" in run.name else 137
    metrics = {}
    for tag in ("lean2_np", "stable_write", "all_write"):
        prefix = (BASE / "output" / run.name if tag == "lean2_np" else run) / "sam31" / tag
        a, b = [
            json.loads((prefix / f"eval_{key}.json").read_text()) for key in ("merged", "lift3d")
        ]
        metrics[tag] = dict(
            recall=a["recall@0.5"],
            precision=a["precision@0.5"],
            merged=a["overmerged_tracks"],
            static=b["static_objects"],
            moving=b["moving_objects"],
            gap=b["same_id_by_gap"]["101-10000"],
        )
    trace = json.loads((run / "sam31/stable_write/merged/states.json").read_text())
    observations = [r for frame in trace for r in frame.values()]
    results[num] = dict(
        frames=len(trace),
        metrics=metrics,
        writes=sum(r[2] for r in observations),
        assigned=len(observations),
        clears=sum(r[3] for r in observations),
        reid=sum(r[1] == "re-id" for r in observations),
        case=examples(run, num, "WoodenBowl" if num == 136 else "BlackSquarePictureFrame"),
    )
(ROOT / "results.json").write_text(json.dumps(results, indent=2))
