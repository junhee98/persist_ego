"""GT diagnosis of dynamic-object tracks (dyn_track.py / dyn_text_track.py output, ADT only; GT is used for evaluation only). GT dynamic objects = ever move > 5 cm, + person.
Per GT dynamic object: visible frames (>= 300 px); covered = frames where one track holds >= 50% of it; tracks = distinct
dominant tracks over its covered frames; main share = covered frames held by its most common track.
Per track: purity = share of its pixels (all frames) on its majority GT object; on static = share on non-dynamic GT.
Frame level vs 'moving now' (> 1 cm over t +- 2): precision of the track pixels flagged moving, recall of moving GT.
usage: eval_dyn_tracks.py <run> <dyn tag>"""
import sys, json, csv, collections, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_sam31 import load_gt_mask
run = Path(__file__).resolve().parents[2] / "output" / sys.argv[1]; tag = sys.argv[2]; step = 2
fj = json.load(open(run / "frames/frames.json")); F = fj["frames"]; seq = Path(__file__).resolve().parents[2] / "dataset/adt/processed" / fj["seq"]
tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
inst = json.load(open(seq / "instances.json")); person = {int(k) for k, v in inst.items() if v["category"] == "person"}
nm = lambda g: inst.get(str(g), {}).get("instance_name", "none")
pos = collections.defaultdict(dict)
for r in csv.DictReader(open(seq / "scene_objects.csv")):
    if int(r["timestamp[ns]"]) >= 0: pos[int(r["object_uid"])][int(r["timestamp[ns]"])] = np.array([float(r[f"t_wo_{a}[m]"]) for a in "xyz"])
ts = {g: (np.array(sorted(p)), np.stack([p[k] for k in sorted(p)])) for g, p in pos.items() if len(p) > 1}
at = lambda g, t: ts[g][1][np.argmin(np.abs(ts[g][0] - t))]
ever = {g for g in ts if np.linalg.norm(ts[g][1] - ts[g][1][0], axis=1).max() > 0.05} | person
obs = collections.defaultdict(list); tpix = collections.defaultdict(collections.Counter); fr = np.zeros(3)
for t in range(2, len(F) - 2, step):
    z = np.load(run / f"dyn/{tag}/frame_{t:06d}.npz"); L = z["label"].astype(np.int64); S = L.shape[0]
    gt = load_gt_mask(seq, tf[F[t]["src_image"]]["segmentation_path"], fj["crop_box"], 1); ix = np.arange(S) * gt.shape[0] // S; gt = gt[ix][:, ix]
    gi, gg = np.unique(gt, return_inverse=True); gg = gg.reshape(gt.shape)
    k = L.ravel() * len(gi) + gg.ravel(); u, c = np.unique(k[L.ravel() > 0], return_counts=True)
    for x, n in zip(u, c): tpix[int(x // len(gi))][int(gi[x % len(gi)])] += n
    for g in set(gi.tolist()) & ever:
        m = gt == g
        if m.sum() < 300: continue
        v = L[m]; b = np.bincount(v); b[0] = 0
        obs[g].append(int(b.argmax()) if b.max() >= 0.5 * m.sum() else 0)
    lo, hi = F[t - 2]["timestamp"], F[t + 2]["timestamp"]
    G = np.isin(gt, list({g for g in ts if np.linalg.norm(at(g, hi) - at(g, lo)) > 0.01} | person)); P = np.isin(L, z["moving"])
    fr += [(P & G).sum(), P.sum(), G.sum()]
print(f"== {sys.argv[1][-22:]} {tag}: frame-level moving precision {fr[0] / max(fr[1], 1):.3f} recall {fr[0] / max(fr[2], 1):.3f}")
for g, o in sorted(obs.items(), key=lambda x: -len(x[1])):
    held = [i for i in o if i]; c = collections.Counter(held)
    print(f"  {nm(g):26s} visible {len(o):4d}  covered {len(held) / len(o):.2f}  tracks {len(c)}  main share {c.most_common(1)[0][1] / len(held) if held else 0:.2f}  {dict(c.most_common(4))}")
W = {i: sum(c.values()) for i, c in tpix.items()}
pur = sum(max(c.values()) for c in tpix.values()) / sum(W.values()); onst = sum(n for c in tpix.values() for g, n in c.items() if g not in ever) / sum(W.values())
print(f"  tracks {len(tpix)}: purity {pur:.3f}, pixels on static GT {onst:.3f}; worst tracks:",
      sorted([(i, nm(c.most_common(1)[0][0]), round(c.most_common(1)[0][1] / W[i], 2), W[i]) for i, c in tpix.items()], key=lambda x: (x[2], -x[3]))[:6])
