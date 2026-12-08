"""Voxel-level comparison against ADT GT (diagnosis only): cocluster.py instances vs a linker tag's ids, on the same
voxels (the MPS points of every 3rd frame, cocluster's voxel grid). Per voxel: its GT object (majority over the frames
that saw it) and each method's label (cocluster instance; linker: majority id at the point's pixel, 0 = none).
  coverage   share of voxels with a label (cocluster: in an instance of >= --min_size voxels)
  purity     share of labelled voxels whose label's majority GT object is theirs
  frag       per GT object (>= 20 voxels, no person / room shell): labels needed to cover 80 % of its labelled voxels
usage: dev_cluster_eval.py <run> <cocluster tag> [linker tag ...]"""
import collections, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_sam31 import load_gt_mask

run = Path(sys.argv[1]); cc = np.load(run / f"cocluster/{sys.argv[2]}.npz"); tags = sys.argv[3:]; min_size = 5
fj = json.load(open(run / "frames/frames.json")); seq = Path(__file__).resolve().parents[2] / "dataset/adt/processed" / fj["seq"]
tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}; inst = json.load(open(seq / "instances.json"))
skip = {int(k) for k, v in inst.items() if v["category"] in ("person", "shelter")} | {0}
keyi = {tuple(k): i for i, k in enumerate(cc["keys"].tolist())}; vs = float(cc["voxel"])
size = np.bincount(cc["inst"]); lab_cc = np.where(size[cc["inst"]] >= min_size, cc["inst"] + 1, 0)
gtv = collections.defaultdict(collections.Counter); lk = {t: collections.defaultdict(collections.Counter) for t in tags}
S = None
for t in range(0, len(fj["frames"]), 3):
    pz = np.load(run / f"da3/mps_points/frame_{t}.npz")
    if S is None:
        S = np.load(run / f"sam_points/sam_mps/frame_000000.npz")["label"].shape[0]
    gt = load_gt_mask(seq, tf[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 1)
    ix = np.arange(S) * gt.shape[0] // S; gt = gt[ix][:, ix]
    u, v = pz["u"].astype(int), pz["v"].astype(int)
    vid = [keyi.get(tuple(k)) for k in np.floor(pz["xyz"] / vs).astype(np.int64).tolist()]
    g = gt[v, u]
    ims = {tg: np.array(Image.open(run / f"sam31/{tg}/merged/ids/{t:06d}.png").resize((S, S), Image.NEAREST))[v, u] for tg in tags}
    for i, j in enumerate(vid):
        if j is None: continue
        gtv[j][int(g[i])] += 1
        for tg in tags: lk[tg][j][int(ims[tg][i])] += 1
V = sorted(gtv); G = np.array([gtv[j].most_common(1)[0][0] for j in V])
def score(L, name):
    keep = ~np.isin(G, list(skip)); L, Gk = L[keep], G[keep]
    lab = L > 0
    maj = {}
    for l in np.unique(L[lab]):
        maj[l] = collections.Counter(Gk[L == l].tolist()).most_common(1)[0][0]
    pur = np.mean([maj[l] == g for l, g in zip(L[lab], Gk[lab])]) if lab.any() else 0
    fr = []
    for g in np.unique(Gk):
        sel = (Gk == g) & lab
        if (Gk == g).sum() < 20 or not sel.any(): continue
        c = np.sort(np.bincount(L[sel]))[::-1]; c = c[c > 0]
        fr.append(int(np.searchsorted(np.cumsum(c) / c.sum(), 0.8) + 1))
    print(f"  {name:14s} voxels {len(L)} coverage {lab.mean():.2f} purity {pur:.3f} frag {np.mean(fr):.2f} (GT objects {len(fr)})")
print(run.name, sys.argv[2])
score(np.array([lab_cc[j] for j in V]), "cocluster")
for tg in tags:
    score(np.array([lk[tg][j].most_common(1)[0][0] for j in V]), tg)
