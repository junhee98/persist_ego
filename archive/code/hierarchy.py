"""Part-whole hierarchy of linked objects from SAM's 3 candidates per prompt (sam_points.py --save_cands), online.

Per frame t: kept mask k came from prompt p as one of p's 3 candidates; a larger candidate of p that is another kept
mask k2 of the frame says k lies inside k2 (a part of it, or something on / in it: SAM's next granularity up). With the
linked ids of a run (sam31/<tag>, e.g. assoc_dyn.py), each such frame counts a relation child id -> parent id.
An id's parent at frame t is the id it was found inside most often up to t, if >= --min_rel times and in >= --min_share
of the frames both were seen. Ids are never merged: the hierarchy sits on top of them.
Writes sam31/<tag>_hier/merged: merged.pkl.gz with two kinds of masks per frame (every leaf mask with its own id, plus
for each parent the union of its own pixels and its descendants' with the parent's id; overlapping), ids/ at the
root level (each pixel's top ancestor), and hierarchy.json (final parent per id with counts).
"""

import argparse
import collections
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name
    src = run / "sam_points" / args.src
    tag_dir = run / "sam31" / args.tag
    out = run / "sam31" / f"{args.tag}_hier"
    (out / "merged/ids").mkdir(parents=True, exist_ok=True)
    rel, co = collections.Counter(), collections.Counter()   # (child, parent) relation frames / co-visible frames
    frames = {}
    n = len(list((tag_dir / "merged/ids").glob("*.png")))
    for t in range(n):
        z = np.load(src / f"frame_{t:06d}.npz")
        c = pickle.load(gzip.open(src / f"frame_{t:06d}_cands.pkl.gz"))
        lab, lp = z["label"], z["label_prompt"]
        ids = np.array(Image.open(tag_dir / f"merged/ids/{t:06d}.png").resize(lab.shape[::-1], Image.NEAREST)).astype(np.int64)
        area = np.array([mask_utils.area(r) for r in c["rle"]])
        q = np.where(c["stab"] >= args.min_stab, c["q"], -1)
        uk = {k + 1: c["map"][p, q[p].argmax()] for k, p in enumerate(lp)}
        u2k = {u: k for k, u in uk.items()}
        kid = {}                                          # label -> linked id (majority of its pixels)
        for k in uk:
            v = ids[lab == k]; v = v[v > 0]
            if len(v):
                kid[k] = int(np.bincount(v).argmax())
        vis = set(kid.values())
        for a, b in list(rel):                            # co-visibility of known relation pairs
            if a in vis and b in vis:
                co[(a, b)] += 1
        for k, p in enumerate(lp):
            k += 1
            if k not in kid:
                continue
            parents = [u2k[u] for u in c["map"][p] if u >= 0 and u != uk[k] and area[u] > area[uk[k]] and u in u2k]
            parents = [kk for kk in parents if kk in kid and kid[kk] != kid[k]]
            if parents:
                k2 = min(parents, key=lambda kk: area[uk[kk]])   # the smallest whole that contains it
                if (kid[k], kid[k2]) not in co:
                    co[(kid[k], kid[k2])] += 1            # first time: this frame counts as co-visible
                rel[(kid[k], kid[k2])] += 1
        parent = {}
        for (a, b), r in rel.items():
            if a in vis and r >= args.min_rel and r >= args.min_share * co[(a, b)] and r > parent.get(a, (0, 0))[0]:
                parent[a] = (r, b)
        parent = {a: b for a, (r, b) in parent.items()}
        def root(a, seen=()):
            return root(parent[a], seen + (a,)) if a in parent and parent[a] not in seen else a
        # outputs: leaves + parents (union of descendants), and root-level ids
        big = np.array(Image.open(tag_dir / f"merged/ids/{t:06d}.png")).astype(np.int64)
        dets = [(int(i), big == i) for i in np.unique(big[big > 0])]
        groups = collections.defaultdict(list)
        for i, m in dets:                                 # every ancestor gets this mask (cycle-safe)
            a, seen = i, {i}
            while a in parent and parent[a] not in seen:
                a = parent[a]; seen.add(a); groups[a].append(m)
        own = dict(dets)
        rle = [{"obj_id": i, "prob": 1.0, "rle": mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))} for i, m in dets]
        for a, ms in groups.items():
            m = np.logical_or.reduce(ms + ([own[a]] if a in own else []))
            rle.append({"obj_id": int(a), "prob": 1.0, "level": "parent",
                        "rle": mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))})
        frames[t] = rle
        lut = {i: root(i) for i, _ in dets}
        rootmap = np.zeros_like(big)
        for i, r in lut.items():
            rootmap[big == i] = r
        Image.fromarray(rootmap.astype(np.uint16)).save(out / f"merged/ids/{t:06d}.png")
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}/{n}: {len(rel)} relations, {len(parent)} ids with a parent now", flush=True)
    with gzip.open(out / "merged.pkl.gz", "wb") as fh:
        pickle.dump({"prompt": "merged", "frame_size": [910, 910], "frames": frames}, fh)
    final = {}
    for (a, b), r in rel.items():
        if r >= args.min_rel and r >= args.min_share * co[(a, b)] and r > final.get(a, (0, 0, 0))[0]:
            final[a] = (r, b, co[(a, b)])
    json.dump({"source": args.tag, "params": vars(args),
               "parent": {int(a): {"parent": int(b), "frames": r, "co_visible": c} for a, (r, b, c) in final.items()}},
              open(out / "merged/hierarchy.json", "w"), indent=1)
    json.dump({"tag": f"{args.tag}_hier", "instances": {}}, open(out / "merged/tracks.json", "w"))
    print(f"{len(final)} ids with a parent at the end", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="sam_on10_dyn", help="sam_points/<src> with --save_cands")
    ap.add_argument("--tag", default="reid_final", help="sam31/<tag>: linked ids")
    ap.add_argument("--min_stab", type=float, default=0.6, help="as sam_points.py (which candidate was kept)")
    ap.add_argument("--min_rel", type=int, default=3)
    ap.add_argument("--min_share", type=float, default=0.5)
    main(ap.parse_args())
