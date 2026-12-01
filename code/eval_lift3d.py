"""Temporal / 3D consistency of lifted instance ids (complements eval_sam31.py, which scores per-frame masks).

  same-id by gap   two viewer points in one 5 cm voxel, from different frames, both labelled: P(same id), by frame gap
  voxel purity     share of labelled points carrying their voxel's majority id
  GT objects       per GT instance seen >= 400 px: distinct dominant ids over the frames it is visible (ideal 1) and the
                   per-frame switch rate, for the objects that move in the sequence vs. static ones

Reads viewer/pcd + viewer/inst3d/<tag>/chunk_*.ids (export_inst3d.py) and sam31/<tag>/merged/ids. Writes
sam31/<tag>/eval_lift3d.json.
"""

import argparse
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from eval_sam31 import load_gt_mask

PERSIST_EGO = Path(__file__).resolve().parents[1]
GAPS = [(1, 3), (4, 10), (11, 30), (31, 100), (101, 10000)]


def voxel_pairs(V, meta, vox=0.05, n=400000):
    xyz, frm = [], []
    for ch in meta["chunks"]:
        p = np.fromfile(V / f"pcd/chunk_{ch['id']:02d}.xyz", np.float32).reshape(-1, 3)
        xyz.append(p); frm.append(ch["owned"][0] + np.searchsorted(np.asarray(ch["counts"]), np.arange(len(p)), side="right"))
    xyz, frm = np.concatenate(xyz), np.concatenate(frm)
    key = np.unique(np.floor(xyz / vox).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    rng = np.random.default_rng(0)
    o = np.argsort(key, kind="stable"); st = np.r_[0, np.flatnonzero(np.diff(key[o])) + 1]; ln = np.diff(np.r_[st, len(o)])
    vs = rng.choice(np.flatnonzero(ln > 1), n)
    a = o[st[vs] + (rng.random(n) * ln[vs]).astype(int)]; b = o[st[vs] + (rng.random(n) * ln[vs]).astype(int)]
    m = frm[a] != frm[b]
    return key, a[m], b[m], np.abs(frm[a[m]] - frm[b[m]])


def main(args):
    run = Path(args.output) / args.name
    V = run / "viewer"; meta = json.load(open(V / "meta.json"))
    key, a, b, gap = voxel_pairs(V, meta)
    ids = np.concatenate([np.fromfile(V / f"inst3d/{args.tag}/chunk_{c['id']:02d}.ids", np.uint16) for c in meta["chunks"]]).astype(np.int64)
    lab = ids > 0
    pair, cnt = np.unique(np.stack([key[lab], ids[lab]], 1), axis=0, return_counts=True)
    best = np.zeros(key.max() + 1, np.int64); np.maximum.at(best, pair[:, 0], cnt)
    both = (ids[a] > 0) & (ids[b] > 0)
    res = {"labelled": float(lab.mean()), "voxel_purity": float(best.sum() / max(lab.sum(), 1)),
           "same_id_by_gap": {f"{lo}-{hi}": float((ids[a] == ids[b])[both & (gap >= lo) & (gap <= hi)].mean()) for lo, hi in GAPS}}

    # GT objects: moving vs static
    fj = json.load(open(run / "frames/frames.json")); seq = Path(args.dataset) / fj["seq"]
    tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    inst = json.load(open(seq / "instances.json"))
    rows = collections.defaultdict(list)
    for r in csv.DictReader(open(seq / "scene_objects.csv")):
        if int(r["timestamp[ns]"]) >= 0:
            rows[r["object_uid"]].append((float(r["t_wo_x[m]"]), float(r["t_wo_y[m]"]), float(r["t_wo_z[m]"])))
    moving = {int(u) for u, r in rows.items() if max(math.dist(r[0], p) for p in r) > 0.05}
    skip = {int(k) for k, v in inst.items() if v["category"] in ("person", "shelter")}
    dom = collections.defaultdict(list)
    for t in range(0, len(fj["frames"]), args.frame_step):
        gt = load_gt_mask(seq, tf[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 2)
        im = np.array(Image.open(run / f"sam31/{args.tag}/merged/ids/{t:06d}.png").resize(gt.shape[::-1], Image.NEAREST))
        for g in np.unique(gt):
            m = gt == g
            if int(g) in skip or str(int(g)) not in inst or m.sum() < 400:
                continue
            v = im[m]; v = v[v > 0]
            dom[int(g)].append(int(np.bincount(v).argmax()) if len(v) > 0.3 * m.sum() else 0)
    for name, sel in [("moving_objects", lambda g: g in moving), ("static_objects", lambda g: g not in moving)]:
        seqs = [s for g, s in dom.items() if sel(g)]
        res[name] = {"n": len(seqs), "distinct_ids": float(np.mean([len(set(s) - {0}) for s in seqs])),
                     "switch_rate": float(np.mean([np.mean([x != y for x, y in zip(s, s[1:])]) for s in seqs if len(s) > 1])),
                     "labelled": float(np.mean([np.mean(np.array(s) > 0) for s in seqs]))}
    json.dump(res, open(run / f"sam31/{args.tag}/eval_lift3d.json", "w"), indent=1)
    print(args.tag, json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frame_step", type=int, default=1)
    main(ap.parse_args())
