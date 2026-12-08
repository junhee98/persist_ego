# per watched GT object: id timeline (dominant output id per frame, compressed into runs) + what each of those ids covers
import sys, json, csv, math, collections, numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/root/dev/junhee/persist_ego/code")
from eval_sam31 import load_gt_mask
run = Path("/root/dev/junhee/persist_ego/output") / sys.argv[1]; tags = sys.argv[2:]
fj = json.load(open(run / "frames/frames.json")); seq = Path("/root/dev/junhee/persist_ego/dataset/adt/processed") / fj["seq"]
tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
inst = json.load(open(seq / "instances.json")); name = lambda g: inst.get(str(g), {}).get("instance_name", str(g))
rows = collections.defaultdict(list)
for r in csv.DictReader(open(seq / "scene_objects.csv")):
    if int(r["timestamp[ns]"]) >= 0: rows[r["object_uid"]].append((float(r["t_wo_x[m]"]), float(r["t_wo_y[m]"]), float(r["t_wo_z[m]"])))
movers = [int(u) for u, r in rows.items() if max(math.dist(r[0], p) for p in r) > 0.3 and inst.get(u, {}).get("category") not in ("person", "shelter")]
watch = [6187322721312854] if len(sys.argv) > 0 and "--cereal" in tags else movers + [6187322721312854]
tags = [t for t in tags if t != "--cereal"]
line = {t: collections.defaultdict(list) for t in tags}; cover = {t: collections.defaultdict(collections.Counter) for t in tags}
for f in range(0, len(fj["frames"]), 2):
    gt = load_gt_mask(seq, tf[fj["frames"][f]["src_image"]]["segmentation_path"], fj["crop_box"], 1)
    for tag in tags:
        im = np.array(Image.open(run / f"sam31/{tag}/merged/ids/{f:06d}.png"))
        g2 = gt if gt.shape == im.shape else np.array(Image.fromarray(gt.astype(np.int32)).resize(im.shape[::-1], Image.NEAREST))
        for i in np.unique(im[im > 0]):
            u, n = np.unique(g2[im == i], return_counts=True)
            for a, b in zip(u, n): cover[tag][int(i)][int(a)] += int(b)
        for g in watch:
            m = g2 == g
            if m.sum() < 300: continue
            v = im[m]; v = v[v > 0]
            line[tag][g].append((f, int(np.bincount(v).argmax()) if len(v) >= 0.3 * m.sum() else 0))
for tag in tags:
    print("=====", tag)
    for g in watch:
        runs = []
        for f, i in line[tag][g]:
            if runs and runs[-1][2] == i and f - runs[-1][1] <= 6: runs[-1][1] = f
            else: runs.append([f, f, i])
        runs = [r for r in runs if r[1] - r[0] >= 4 or r[2]]
        print(f" {name(g)}: " + " ".join(f"{a}-{b}:{i}" for a, b, i in runs[:40]))
        for i in sorted({r[2] for r in runs if r[2]}):
            tot = sum(cover[tag][i].values()); top = cover[tag][i].most_common(4)
            print(f"     id {i}: " + ", ".join(f"{name(a) if a else 'none'} {b / tot:.0%}" for a, b in top))
