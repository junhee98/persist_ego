"""Dev diagnostics of a linker tag against ADT GT (diagnosis only, never used by the method):
moved  precision / recall of tracks.json moved_ids vs GT objects that moved > 5 cm (each id -> its majority GT object)
break  for GT objects that move: share of their frames, split by phase (GT speed > 5 cm/s or not), whose dominant id
       is not the object's main id (lost = no id), and the objects' mean number of distinct ids
usage: dev_score.py <run> <tag> [sam folder]"""
import bisect, collections, csv, json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_sam31 import load_gt_mask

run = Path(sys.argv[1]); tag = sys.argv[2]
fj = json.load(open(run / "frames/frames.json")); seq = Path(__file__).resolve().parents[2] / "dataset/adt/processed" / fj["seq"]
tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}; inst = json.load(open(seq / "instances.json"))
pose = collections.defaultdict(list)
for r in csv.DictReader(open(seq / "scene_objects.csv")):
    if int(r["timestamp[ns]"]) >= 0:
        pose[int(r["object_uid"])].append((int(r["timestamp[ns]"]), float(r["t_wo_x[m]"]), float(r["t_wo_y[m]"]), float(r["t_wo_z[m]"])))
skip = {int(k) for k, v in inst.items() if v["category"] in ("person", "shelter")}
moving = {u for u, r in pose.items() if max(math.dist(r[0][1:], p[1:]) for p in r) > 0.05 and u not in skip}
def speed(u, ts):
    r = pose[u]; T = [x[0] for x in r]; a = min(bisect.bisect_left(T, ts - 2e8), len(r) - 1); b = min(bisect.bisect_left(T, ts + 2e8), len(r) - 1)
    return math.dist(r[a][1:], r[b][1:]) / max((r[b][0] - r[a][0]) / 1e9, 1e-3)
pix = collections.defaultdict(collections.Counter); track = collections.defaultdict(list)
for t in range(len(fj["frames"])):
    gt = load_gt_mask(seq, tf[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 4)
    im = np.array(Image.open(run / f"sam31/{tag}_final/merged/ids/{t:06d}.png").resize(gt.shape[::-1], Image.NEAREST))
    if t % 3 == 0:
        m = im > 0
        for (i, g), n in zip(*np.unique(np.stack([im[m], gt[m]], 1), axis=0, return_counts=True)):
            pix[int(i)][int(g)] += n
    for g in np.unique(gt):
        if int(g) not in moving: continue
        mm = gt == g
        if mm.sum() < 100: continue
        v = im[mm]; v = v[v > 0]
        track[int(g)].append((int(np.bincount(v).argmax()) if len(v) > 0.3 * mm.sum() else 0, speed(int(g), int(fj["frames"][t]["timestamp"])) > 0.05))
lab = {i: c.most_common(1)[0][0] for i, c in pix.items() if sum(c.values()) > 500}
flag = set(json.load(open(run / f"sam31/{tag}_final/merged/tracks.json"))["moved_ids"])
truth = {i for i in lab if lab[i] in moving}
tp = len(flag & truth); P = tp / max(1, len(flag & set(lab))); R = tp / max(1, len(truth))
out = {"moved_P": round(P, 2), "moved_R": round(R, 2), "moved_n": len(flag & set(lab))}
for ph in (True, False):
    n = bad = lost = 0
    for g, s in track.items():
        ids = [x[0] for x in s if x[0]]; main = collections.Counter(ids).most_common(1)[0][0] if ids else -1
        for fid, mv in s:
            if mv != ph: continue
            n += 1; bad += fid != main; lost += fid == 0
    k = "carry" if ph else "rest"
    out[f"{k}_off"] = round(bad / max(1, n), 2); out[f"{k}_lost"] = round(lost / max(1, n), 2)
out["mv_ids"] = round(np.mean([len({x[0] for x in s if x[0]}) for s in track.values()]), 1)
print(" ".join(f"{k} {v}" for k, v in out.items()))
