"""Online linking of the per-frame text-prompted SAM 3 masks (sam_text.py) into 3D objects, on mv_geom.py's geometry.

State (past frames only): per past frame the object of each grid pixel; per anchor a streaming majority vote (as the
3D prompts' votes before, but anchors are never sent to SAM); per object its accumulated noun scores.
Per frame t, for every mask k of the label map:
  1 transfer  the mask's pixels that mv_geom.py found consistent in past views take those views' objects there (each
              known pixel splits one vote over its views); IoU of the mask with object o over the known pixels:
              |mask & o| / (|mask known| + |o in frame t| - |mask & o|)
  2 anchors   share of the mask's visible, already voted anchors that belong to o
  3 semantics cosine of the mask's per-noun scores and o's accumulated ones; score x (0.5 + 0.5 cos) (--sem)
  4 score     mean(anchor share, transfer IoU) (IoU alone without voted anchors) x semantics; one-to-one, best first,
              >= --min_score; otherwise a new object if the mask's SAM score >= --new_min (else left without object)
  5 update    the mask's anchors vote for its object, its noun scores add up, its pixels become frame t's object map;
              an object gets its id at its --min_frames-th frame (never revised)
Map points (mv_geom.py) take the object of the pixel that added them, then every consistent later pixel votes.
Writes output/<name>/sam31/<tag>/merged (id maps at 910 px, tracks.json, merged.pkl.gz: eval_sam31.py), the map as the
viewer cloud (viewer/pcd + meta.json, run export_viewer.py first) and viewer/inst3d/<tag> (eval_lift3d.py); --map_only
writes the map cloud only.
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

from map_fuse import CHUNK, write_inst3d
from sam_points_assoc import Votes

PERSIST_EGO = Path(__file__).resolve().parents[1]
G = 252


def write_map(run, lab=None, tag=None, merged=None):
    """The alive map points (final positions) as the viewer cloud, grouped by the frame that added them; + inst3d."""
    V = run / "viewer"
    m = np.load(run / "geom/map.npz")
    live = m["alive"]
    frm, pix, xyz = m["frame"][live], m["pix"][live], m["xyz"][live]
    o = np.argsort(frm, kind="stable"); frm, pix, xyz = frm[o], pix[o], xyz[o]
    rgb = np.zeros((len(frm), 3), np.uint8)
    for t in np.unique(frm):
        s = frm == t
        img = np.load(run / f"da3/results_output/frame_{t}.npz")["image"]
        rgb[s] = img[2 * (pix[s] // G) + 1, 2 * (pix[s] % G) + 1]
    smeta = json.load(open(V / "meta.json"))
    n = smeta["n_frames"]
    (V / "pcd").mkdir(exist_ok=True)
    for f in (V / "pcd").glob("chunk_*"):
        f.unlink()
    chunks = []
    for k, s in enumerate(range(0, n, CHUNK)):
        e = min(s + CHUNK, n); mm = (frm >= s) & (frm < e)
        xyz[mm].astype(np.float32).tofile(V / f"pcd/chunk_{k:02d}.xyz"); rgb[mm].tofile(V / f"pcd/chunk_{k:02d}.rgb")
        chunks.append({"id": k, "range": [s, e], "owned": [s, e], "n_points": int(mm.sum()),
                       "counts": np.searchsorted(frm[mm], np.arange(s, e), side="right").tolist()})
    meta = dict(smeta, chunks=chunks, chunk_size=CHUNK, overlap=0, map={"src": "mv_geom.py"})
    for i, f in enumerate(meta["frames"]):
        f["chunk"] = i // CHUNK
    json.dump(meta, open(V / "meta.json", "w"))
    print(f"map cloud: {len(frm)} points", flush=True)
    if lab is not None:
        write_inst3d(run, V, tag, lab[live][o], xyz, frm, n, merged)


def main(args):
    run = Path(args.output) / args.name
    if args.map_only:
        write_map(run)
        return
    n = len(np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 16))
    mp = np.load(run / "geom/map.npz"); n_pts = len(mp["frame"])
    bank = np.full((n, G * G), -1, np.int64)           # object of each grid pixel of past frames
    pts = np.full((n, G * G), -1, np.int64)            # map point born at (frame, pixel)
    av, pv = Votes(), Votes()                          # anchor votes, map point votes
    pv.grow(n_pts)
    nouns_o = []                                       # per object: noun -> accumulated score
    seen, rid, frames = [], {}, []
    st = collections.Counter(); best_unmatched = []
    for t in range(n):
        g = np.load(run / f"geom/frame_{t:06d}.npz")
        z = np.load(run / f"sam_text/{args.src}/frame_{t:06d}.npz")
        lab = z["label"].astype(np.int64)
        pts[t] = g["pts"]
        born = np.flatnonzero(g["pts"] >= 0)
        lg = lab[1::2, 1::2].ravel()
        # 1 transfer: (pixel, view) pairs with a past object, each known pixel = one vote split over its views
        views, corr = g["views"], g["corr"]
        P, O, Wt = [], [], []
        if len(views):
            ids = np.where(corr >= 0, bank[views[:, None], np.maximum(corr, 0)], -1)          # (V, GG)
            nv = (ids >= 0).sum(0)
            vi, p = np.nonzero(ids >= 0)
            P, O, Wt = p, ids[vi, p], 1.0 / nv[p]
            # map point votes: a consistent pixel with an object votes for the view's map point there
            q = corr[vi, p]; pt = pts[views[vi], q]
        P, O, Wt = np.asarray(P, np.int64), np.asarray(O, np.int64), np.asarray(Wt, float)
        n_o = {}
        if len(O):
            uo, inv = np.unique(O, return_inverse=True)
            n_o = dict(zip(uo.tolist(), np.bincount(inv, Wt).tolist()))
        ks = np.unique(lab[lab > 0]).tolist()
        mk = lg[P] if len(P) else np.zeros(0, np.int64)
        inter = collections.defaultdict(float)
        if len(P):
            sel = mk > 0
            key, inv = np.unique(np.stack([mk[sel], O[sel]], 1), axis=0, return_inverse=True)
            for (k_, o_), w in zip(key.tolist(), np.bincount(inv.ravel(), Wt[sel]).tolist()):
                inter[(k_, o_)] = w
        known_k = {}
        if len(P):
            kk = mk > 0
            if kk.any():
                uk, ik = np.unique(mk[kk], return_inverse=True)
                known_k = dict(zip(uk.tolist(), np.bincount(ik.ravel(), Wt[kk]).tolist()))
        # 2 anchors in each mask
        a_idx, a_uv = g["a_idx"].astype(np.int64), g["a_uv"]
        av.grow(int(a_idx.max()) + 1 if len(a_idx) else 0)
        a_in = lab[np.clip(a_uv[:, 1].astype(int), 0, 503), np.clip(a_uv[:, 0].astype(int), 0, 503)] if len(a_idx) else np.zeros(0, int)
        # 3 semantics: per mask, noun -> score
        sem_k = collections.defaultdict(dict)
        for k_, nn, sc in zip(z["det_label"].tolist(), z["det_noun"].tolist(), z["det_score"].tolist()):
            sem_k[k_][nn] = max(sem_k[k_].get(nn, 0.0), sc)
        score_k = {k_ + 1: float(s) for k_, s in enumerate(z["score"].tolist())}
        cands, allbest = [], {}
        for k in ks:
            al = av.lab[a_idx[a_in == k]]; al = al[al >= 0]
            share = collections.Counter(al.tolist())
            objs = set(share) | {o_ for (k_, o_) in inter if k_ == k}
            for o in objs:
                it = inter.get((k, o), 0.0)
                iou = it / max(known_k.get(k, 0.0) + n_o.get(o, 0.0) - it, 1e-9) if it else 0.0
                s = (share[o] / len(al) + iou) / 2 if len(al) else iou
                if args.sem and nouns_o[o] and sem_k.get(k):
                    a_, b_ = sem_k[k], nouns_o[o]
                    dot = sum(v * b_.get(w, 0.0) for w, v in a_.items())
                    cos = dot / (np.sqrt(sum(v * v for v in a_.values())) * np.sqrt(sum(v * v for v in b_.values())) + 1e-9)
                    s *= 0.5 + 0.5 * cos
                allbest[k] = max(allbest.get(k, 0.0), s)
                if s >= args.min_score:
                    cands.append((s, k, o))
        assign, used = {}, set()
        for s, k, o in sorted(cands, reverse=True):
            if k not in assign and o not in used:
                assign[k] = o; used.add(o)
        for k in ks:
            st["masks"] += 1
            if k in assign:
                st["matched"] += 1
            else:
                best_unmatched.append(allbest.get(k, 0.0))
                if score_k.get(k, 0.0) < args.new_min:
                    st["skipped_low_score"] += 1
                    continue
                st["new"] += 1
                assign[k] = len(seen); seen.append(0); nouns_o.append({})
            o = assign[k]; seen[o] += 1
            av.add(a_idx[a_in == k], o)
            for w, v in sem_k.get(k, {}).items():
                nouns_o[o][w] = nouns_o[o].get(w, 0.0) + v
            if seen[o] >= args.min_frames and o not in rid:
                rid[o] = len(rid) + 1
        lut = np.full(int(lab.max()) + 1, -1, np.int64)
        for k, o in assign.items():
            lut[k] = o
        bank[t] = lut[lg]
        # map points: born ones start with their pixel's object, consistent later pixels vote for the view's point
        if len(born):
            b = bank[t][born]; pv.lab[g["pts"][born]] = b; pv.conf[g["pts"][born]] = (b >= 0).astype(np.int32)
        if len(views) and len(P):
            ob = bank[t][P]; ok = (pt >= 0) & (ob >= 0)
            if ok.any():
                for o in np.unique(ob[ok]):
                    s = ok & (ob == o)
                    pv.add(pt[s], int(o))
        frames.append((lab, {k: rid.get(o, 0) for k, o in assign.items()}))
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}: {len(seen)} objects, {len(rid)} with id", flush=True)
    out = run / "sam31" / args.tag
    (out / "merged/ids").mkdir(parents=True, exist_ok=True)
    rle, n_inst = {}, collections.Counter()
    for t, (lab, asg) in enumerate(frames):
        lut = np.zeros(int(lab.max()) + 1, np.uint16)
        for k, i in asg.items():
            lut[k] = i
        big = np.array(Image.fromarray(lut[lab]).resize((910, 910), Image.NEAREST))
        Image.fromarray(big).save(out / f"merged/ids/{t:06d}.png")
        ids_t = np.unique(big[big > 0])
        rle[t] = [{"obj_id": int(i), "prob": 1.0, "rle": mask_utils.encode(np.asfortranarray((big == i).astype(np.uint8)))} for i in ids_t]
        n_inst.update(ids_t.tolist())
    names = {rid[o]: max(nouns_o[o], key=nouns_o[o].get) if nouns_o[o] else "" for o in rid}
    json.dump({"tag": args.tag, "method": "SAM 3 text masks (scene describer) + multi-view transfer / anchor / noun linking",
               "n_instances": len(rid), "objects_created": len(seen), "params": vars(args),
               "instances": {i: {"label": names.get(i, ""), "n_frames": c} for i, c in n_inst.items()}},
              open(out / "merged/tracks.json", "w"), indent=1)
    with gzip.open(out / "merged.pkl.gz", "wb") as fh:
        pickle.dump({"prompt": "merged", "frame_size": [910, 910], "frames": rle}, fh)
    print(f"{len(seen)} objects created, {len(rid)} with id; masks {st['masks']}: matched {st['matched'] / st['masks']:.3f}, "
          f"new {st['new'] / st['masks']:.3f}, skipped (SAM score < new_min) {st['skipped_low_score'] / st['masks']:.3f}; "
          f"unmatched masks' best score: 0 {np.mean(np.array(best_unmatched) == 0):.2f}, (0, {args.min_score}) "
          f"{np.mean((np.array(best_unmatched) > 0) & (np.array(best_unmatched) < args.min_score)):.2f}, >= (lost 1:1) "
          f"{np.mean(np.array(best_unmatched) >= args.min_score):.2f}", flush=True)
    lut = np.array([rid.get(o, 0) for o in range(len(seen))] + [0], np.int64)       # index -1 -> 0
    write_map(run, lut[pv.lab[:n_pts]], args.tag, out / "merged")
    inst = json.load(open(run / f"viewer/inst3d/{args.tag}/instances.json"))
    for i, v in inst.items():
        v["label"] = names.get(int(i), "")
    json.dump(inst, open(run / f"viewer/inst3d/{args.tag}/instances.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_mv")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="desc_qwen35_9b", help="sam_text/<src> masks")
    ap.add_argument("--tag", default="desc_qwen35_9b_obj")
    ap.add_argument("--min_score", type=float, default=0.3)
    ap.add_argument("--min_frames", type=int, default=3)
    ap.add_argument("--new_min", type=float, default=0.4, help="min SAM score of a mask that starts a new object")
    ap.add_argument("--sem", type=int, default=1, help="noun-score similarity in the linking score")
    ap.add_argument("--map_only", action="store_true", help="only write the map as the viewer cloud")
    main(ap.parse_args())
