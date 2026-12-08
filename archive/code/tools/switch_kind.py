# moving GT objects: id changes between consecutive observations, split by the frames the object was not visible in between
import sys, json, csv, math, collections, numpy as np, os
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/root/dev/junhee/persist_ego/code")
from eval_sam31 import load_gt_mask
run = Path("/root/dev/junhee/persist_ego/output") / sys.argv[1]; tag = sys.argv[2]
fj = json.load(open(run / "frames/frames.json")); seq = Path("/root/dev/junhee/persist_ego/dataset/adt/processed") / fj["seq"]
tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
inst = json.load(open(seq / "instances.json"))
rows = collections.defaultdict(list)
for r in csv.DictReader(open(seq / "scene_objects.csv")):
    if int(r["timestamp[ns]"]) >= 0: rows[r["object_uid"]].append((float(r["t_wo_x[m]"]), float(r["t_wo_y[m]"]), float(r["t_wo_z[m]"])))
movers = [int(u) for u, r in rows.items() if max(math.dist(r[0], p) for p in r) > 0.3 and inst.get(u, {}).get("category") not in ("person", "shelter")]
obs = collections.defaultdict(list)          # gt -> [(t, dominant id or 0)]
for t in range(len(fj["frames"])):
    gt = load_gt_mask(seq, tf[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 2)
    im = None
    for g in movers:
        m = gt == g
        if m.sum() < 100: continue
        if im is None: im = np.array(Image.open(run / f"sam31/{tag}/merged/ids/{t:06d}.png").resize(m.shape[::-1], Image.NEAREST))
        v = im[m]; v = v[v > 0]
        obs[g].append((t, int(np.bincount(v).argmax()) if len(v) > 0.3 * m.sum() else 0))
kinds = collections.Counter(); total_obs = 0
for g, o in obs.items():
    lab = [(t, i) for t, i in o if i > 0]; total_obs += len(o)
    for (t0, a), (t1, b) in zip(lab, lab[1:]):
        if a != b:
            gap = t1 - t0
            kinds["in view (gap <= 3 frames)" if gap <= 3 else ("short absence (4-30)" if gap <= 30 else "re-entry (> 30 frames)")] += 1
print(sys.argv[1][-30:], "movers", len(movers), "observations", total_obs, "| id changes:", dict(kinds))
