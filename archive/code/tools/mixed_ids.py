import sys, json, collections, numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/root/dev/junhee/persist_ego/code")
from eval_sam31 import load_gt_mask
run = Path("/root/dev/junhee/persist_ego/output") / sys.argv[1]; tag = sys.argv[2]
fj = json.load(open(run / "frames/frames.json")); seq = Path("/root/dev/junhee/persist_ego/dataset/adt/processed") / fj["seq"]
tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
inst = json.load(open(seq / "instances.json")); gl = sorted(int(k) for k in inst); gi = {g: j + 1 for j, g in enumerate(gl)}; nm = lambda j: inst[str(gl[j - 1])]["instance_name"][:18]
bad = {int(k) for k, v in inst.items() if v["category"] in ("person", "shelter")} | {0}
cover = collections.defaultdict(collections.Counter); first = {}
for f in range(0, len(fj["frames"]), 4):
    gt = load_gt_mask(seq, tf[fj["frames"][f]["src_image"]]["segmentation_path"], fj["crop_box"], 1)
    im = np.array(Image.open(run / f"sam31/{tag}/merged/ids/{f:06d}.png"))
    gt = gt[(np.arange(im.shape[0]) * gt.shape[0] // im.shape[0])][:, (np.arange(im.shape[1]) * gt.shape[1] // im.shape[1])]
    ok = (im > 0) & ~np.isin(gt, list(bad)) & np.isin(gt, gl)
    gt = np.vectorize(lambda x: gi.get(int(x), 0), otypes=[np.int64])(gt) if ok.any() else gt
    for i, g in zip(im[ok], gt[ok]): pass
    pair = im[ok].astype(np.int64) * (1 << 40) + gt[ok].astype(np.int64)
    u, n = np.unique(pair, return_counts=True)
    for p, c in zip(u, n):
        cover[int(p >> 40)][int(p & ((1 << 40) - 1))] += int(c); first.setdefault((int(p >> 40), int(p & ((1 << 40) - 1))), f)
rows = []
for i, c in cover.items():
    s = sum(c.values())
    if sum(1 for v in c.values() if v >= 0.1 * s) >= 2: rows.append((s, i, [(nm(g), f"{v/s:.0%}", first[i, g]) for g, v in c.most_common(3)]))
tot = sum(sum(c.values()) for c in cover.values()); print(tag, f"mixed share {sum(r[0] for r in rows) / tot:.3f}")
for r in sorted(rows, reverse=True)[:int(sys.argv[3])]: print(r)
