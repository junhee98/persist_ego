"""Which appearance feature (and memory) re-identifies objects best? GT-based comparison on one SAM run.

Every kept mask of sam_points/<src> (run with --save_emb) whose pixels are >= --purity one GT object (not the apartment
shell, background or a person) is an observation: frame, GT object, confidence c = sigmoid(object score) x predicted
IoU, and its features: SAM object pointer (ptr), mask-pooled SAM 3 detector features (pe), tracker-branch features (s2)
and DINOv3 (dino, feat3d of --feat_run, pooled on the mask).
Re-id test: a query is an observation at frame t; each GT object's memory is built from its observations at frames
<= t - --gap; the query's object must have one. Memories: last (most recent), top1 (highest c), mean (mean of the
normalised features), bank (max cosine over all memory observations). Reported: rank-1 accuracy over all objects with
a memory, and among those of the query's category only (similar-looking objects), per feature x memory.
Writes sam_points/<src>/reid_feats.json.
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from eval_sam31 import load_gt_mask

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504


def main(args):
    run = Path(args.output) / args.name
    src = run / "sam_points" / args.src
    fj = json.load(open(run / "frames/frames.json")); seq = Path(args.dataset) / fj["seq"]
    tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    inst = json.load(open(seq / "instances.json"))
    dino = np.load(Path(args.output) / args.feat_run / "feat3d" / args.feat / "feats.npy", mmap_mode="r")
    obs = collections.defaultdict(list)                   # feature -> rows
    meta = []                                             # (t, gt, c)
    n_fr = len(fj["frames"])
    for t in range(0, n_fr, args.every):
        z = np.load(src / f"frame_{t:06d}.npz")
        if "ptr" not in z.files or not len(z["label_prompt"]):
            continue
        gt = load_gt_mask(seq, tf[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 1)
        ix = (np.arange(S) * gt.shape[0] / S).astype(int); gt = gt[np.ix_(ix, ix)].astype(np.int64)
        lab = z["label"]
        g = dino.shape[1]; fi = np.arange(S) * g // S
        D = np.asarray(dino[t], np.float32)
        for k in range(len(z["label_prompt"])):
            sel = lab == k + 1
            if sel.sum() < args.min_px:
                continue
            u, c = np.unique(gt[sel], return_counts=True)
            g_id = int(u[c.argmax()]); e = inst.get(str(g_id))
            if c.max() < args.purity * sel.sum() or e is None or e["category"] in ("shelter", "person"):
                continue
            vv, uu = np.nonzero(sel)
            d = D[fi[vv], fi[uu]].mean(0)
            for name, f in (("ptr", z["ptr"][k]), ("pe", z["pe"][k]), ("s2", z["s2"][k]), ("dino", d)):
                f = np.asarray(f, np.float32)
                obs[name].append(f / (np.linalg.norm(f) + 1e-6))
            meta.append((t, g_id, float(1 / (1 + np.exp(-z["objscore"][k])) * z["q"][k])))
    T = np.array([m[0] for m in meta]); G = np.array([m[1] for m in meta]); C = np.array([m[2] for m in meta])
    cat = {g: inst[str(g)]["category"] for g in np.unique(G)}
    F = {k: np.stack(v) for k, v in obs.items()}
    print(f"{len(meta)} observations of {len(np.unique(G))} GT objects", flush=True)
    res = {}
    qs = np.flatnonzero(T >= T.min() + args.gap)[::args.q_every]
    for name, X in F.items():
        acc = collections.defaultdict(list)
        for q in qs:
            t = T[q]
            mem = np.flatnonzero(T <= t - args.gap)
            objs = np.unique(G[mem])
            if G[q] not in objs:
                continue
            sims = {}
            for o in objs:
                idx = mem[G[mem] == o]
                s = X[idx] @ X[q]
                m = X[idx].mean(0); m /= np.linalg.norm(m) + 1e-6
                sims[o] = {"last": s[np.argmax(T[idx])], "top1": s[np.argmax(C[idx])], "mean": float(m @ X[q]), "bank": s.max()}
            for mt in ("last", "top1", "mean", "bank"):
                best = max(objs, key=lambda o: sims[o][mt])
                acc[mt + "_all"].append(best == G[q])
                same = [o for o in objs if cat[o] == cat[G[q]]]
                if len(same) > 1:
                    acc[mt + "_samecat"].append(max(same, key=lambda o: sims[o][mt]) == G[q])
        res[name] = {k: round(float(np.mean(v)), 3) for k, v in acc.items()} | {"n_queries": len(acc["top1_all"]),
                                                                                  "n_samecat": len(acc["top1_samecat"])}
        print(name, res[name], flush=True)
    json.dump({"params": vars(args), "n_obs": len(meta), "results": res}, open(src / "reid_feats.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_hold")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--src", default="sam_on5_emb")
    ap.add_argument("--feat_run", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_map")
    ap.add_argument("--feat", default="dinov3_vitl16")
    ap.add_argument("--every", type=int, default=2, help="use every n-th frame")
    ap.add_argument("--q_every", type=int, default=5, help="use every n-th eligible observation as a query")
    ap.add_argument("--gap", type=int, default=100, help="memory: observations at least this many frames before the query")
    ap.add_argument("--purity", type=float, default=0.6)
    ap.add_argument("--min_px", type=int, default=200)
    main(ap.parse_args())
