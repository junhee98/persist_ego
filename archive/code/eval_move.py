"""object_move.py against ADT GT: the objects that move in the sequence (scene_objects.csv, > 5 cm).

  per GT object (frames it is visible, >= 1500 px at 504)
    followed      share of its moving frames (speed > 5 cm/s) where a followed object covers >= 30% of it, per GT segment
    ids           distinct followed objects that covered it
    precision     of the followed pixels on it, the share inside its GT mask (hand / background picked up with it)
  per followed object
    episodes      pick-up / put-down frames (vs the GT segments)
    on object     followed frames whose region is mostly (>= 50%) on a GT moving object
    put down      its put-down points inside the GT object's box at that frame (3 cm margin)
  per stitched part (object_stitch.py, --stitch): its model moved by its pose vs by the GT motion since the frame its
                  frame is the world of (rest: before the pick-up; a new part: its first frame); ADD (mean point
                  distance) and rotation error on its posed frames per episode and at the last frame; model_in_gt_box:
                  its model inside the GT box at that frame
  per map run     trail: static map points added while the object moved that lie inside its GT box at that frame
                  (1 cm margin); start place: points inside the box at its first pose added before / after the first move
Prints JSON lines.
"""

import argparse
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from eval_map import load
from eval_sam31 import load_gt_mask
from run_da3_gt_pose import ROT90

PERSIST_EGO = Path(__file__).resolve().parents[1]


def quat(a):
    qw, qx, qy, qz = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    return np.stack([np.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)], -1),
                     np.stack([2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)], -1),
                     np.stack([2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)], -1)], 1)


def gt_objects(run, dataset):
    """Moving GT objects: per frame pose in the run's world (first camera), box (object frame), speed, segments."""
    fj = json.load(open(run / "frames/frames.json"))
    seq = Path(dataset) / fj["seq"]
    tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    inst, boxes = json.load(open(seq / "instances.json")), json.load(open(seq / "3dbox_query.json"))
    traj = collections.defaultdict(list)
    for r in csv.DictReader(open(seq / "scene_objects.csv")):
        if int(r["timestamp[ns]"]) >= 0:
            traj[int(r["object_uid"])].append([int(r["timestamp[ns]"])] + [float(r[k]) for k in
                ("t_wo_x[m]", "t_wo_y[m]", "t_wo_z[m]", "q_wo_w", "q_wo_x", "q_wo_y", "q_wo_z")])
    ts = np.array([f["timestamp"] for f in fj["frames"]], dtype=np.float64)
    w = np.linalg.inv(np.array(tf[fj["frames"][0]["src_image"]]["transform_matrix"]) @ ROT90.T)
    out = {}
    for u, v in traj.items():
        a = np.array(sorted(v), dtype=np.float64)
        if max(math.dist(a[0, 1:4], p) for p in a[:, 1:4]) <= 0.05:
            continue
        i = np.clip(np.searchsorted(a[:, 0], ts), 0, len(a) - 1)
        T = np.tile(np.eye(4), (len(ts), 1, 1)); T[:, :3, :3] = quat(a[i, 4:8]); T[:, :3, 3] = a[i, 1:4]
        T = w @ T
        pos = T[:, :3, 3]
        speed = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.diff(ts / 1e9)]
        segs = []
        for t in np.flatnonzero(speed > 0.05):
            if segs and t - segs[-1][1] <= 10:
                segs[-1][1] = int(t)
            else:
                segs.append([int(t), int(t)])
        lo, hi = np.array(boxes[str(u)]["gt_aabb_object"]).reshape(3, 2).T
        out[u] = {"name": inst[str(u)]["category"], "T": T, "speed": speed, "segments": segs, "box": (lo, hi)}
    return out, seq, fj, tf


def inside(X, T, box, margin=0.01):
    Ti = np.linalg.inv(T)
    p = X @ Ti[:3, :3].T + Ti[:3, 3]
    return np.all((p >= box[0] - margin) & (p <= box[1] + margin), 1)


def main(args):
    O = Path(args.output)
    run = O / args.name
    gt, seq, fj, tf = gt_objects(run, args.dataset)
    objs = json.load(open(run / f"viewer/dynamic/{args.tag}.json"))["objects"]
    active = {o["id"]: set() for o in objs}                             # frames inside a kept episode
    for o in objs:
        for e in o["episodes"]:
            active[o["id"]] |= set(range(e["start"], (e["end"] if e["end"] >= 0 else len(fj["frames"]) - 1) + 1))
    per_gt = {u: collections.defaultdict(list) for u in gt}
    on_obj = collections.Counter(); n_fol = collections.Counter()
    for t in range(len(fj["frames"])):
        dyn = np.array(Image.open(run / f"dynamic_ids/{t:06d}.png")).astype(np.int64)
        dyn[~np.isin(dyn, [i for i in active if t in active[i]])] = 0
        if not dyn.any() and not any(g["speed"][t] > 0.05 for g in gt.values()):
            continue
        m = load_gt_mask(seq, tf[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 1)
        ix = ((np.arange(504) + 0.5) * m.shape[0] / 504).astype(int)
        m = m[ix][:, ix]
        movers = np.isin(m, list(gt))
        for i in np.unique(dyn[dyn > 0]):
            n_fol[i] += 1; on_obj[i] += int(movers[dyn == i].mean() >= 0.5)
        for u, g in gt.items():
            G = m == u
            if G.sum() < 1500:
                continue
            ids, cnt = np.unique(dyn[G], return_counts=True)
            cov = {int(i): c / G.sum() for i, c in zip(ids, cnt) if i > 0}
            best = max(cov, key=cov.get) if cov else 0
            seg = next((k for k, s in enumerate(g["segments"]) if s[0] <= t <= s[1]), -1)
            if g["speed"][t] > 0.05:
                per_gt[u][seg].append((best if best and cov[best] >= 0.3 else 0, (dyn[G] == best).sum() / max((dyn == best).sum(), 1) if best else np.nan))
    for u, g in gt.items():
        row = {"gt": g["name"], "segments": []}
        for k, s in enumerate(g["segments"]):
            a = per_gt[u][k]
            if not a:
                continue
            fol = [i for i, _ in a if i]
            row["segments"].append({"frames": s, "visible_moving": len(a), "followed": round(len(fol) / len(a), 3),
                                    "ids": sorted(set(fol)), "precision": round(float(np.nanmean([p for i, p in a if i])), 3) if fol else None})
        print(json.dumps(row), flush=True)
    for o in objs:
        r = {"object": o["id"], "episodes": [[e["start"], e["end"], e["by"], e["how"]] for e in o["episodes"]],
             "followed_frames": n_fol[o["id"]], "on_object": round(on_obj[o["id"]] / max(n_fol[o["id"]], 1), 3)}
        xyz = np.fromfile(run / f"viewer/dynamic/{args.tag}/obj_{o['id']}.xyz", np.float32).reshape(-1, 3)
        for e in o["episodes"]:
            if e["how"] == "put down":
                off, c = o["blocks"][o["show"][e["end"] - o["first"]]]
                P = xyz[off:off + c]
                r.setdefault("put_down_in_gt_box", []).append(round(max(float(inside(P, g["T"][e["end"]], g["box"], 0.03).mean()) for g in gt.values()), 3))
        print(json.dumps(r), flush=True)
    sj = run / f"viewer/dynamic/{args.stitch}.json"
    for o in (json.load(open(sj))["objects"] if args.stitch and sj.exists() else []):
        if not o["posed"]:
            continue
        X = np.fromfile(run / f"viewer/dynamic/{args.stitch}/obj_{o['id']}_{o['part']}.xyz", np.float32).reshape(-1, 3).astype(np.float64)
        Tp = np.load(run / f"viewer/dynamic/{args.stitch}/poses_{o['id']}_{o['part']}.npy")
        ref = o["anchor"] if o["anchor"] >= 0 else o["episodes"][0]["start"] - 1   # the frame the part's frame is the world of
        g = max(gt.values(), key=lambda g: inside(X, g["T"][ref], g["box"], 0.05).mean())
        def err(f, T):
            G = g["T"][f] @ np.linalg.inv(g["T"][ref])
            add = np.linalg.norm(X @ T[:3, :3].T + T[:3, 3] - (X @ G[:3, :3].T + G[:3, 3]), axis=1).mean()
            return add, np.degrees(np.arccos(np.clip((np.trace(T[:3, :3] @ G[:3, :3].T) - 1) / 2, -1, 1)))
        r = {"stitched": o["id"], "part": o["part"], "anchor": o["anchor"], "gt": g["name"],
             "model_in_gt_box": round(float(inside(X, g["T"][ref], g["box"], 0.03).mean()), 3), "posed": len(o["posed"]), "episodes": []}
        for e in o["episodes"]:
            fr = [f for f in o["posed"] if e["start"] <= f <= e["end"]]
            if not fr:
                continue
            a = np.array([err(f, Tp[f]) for f in fr])
            r["episodes"].append({"frames": [e["start"], e["end"]], "posed": len(fr), "add_med": round(float(np.median(a[:, 0])), 3),
                                  "add_p90": round(float(np.percentile(a[:, 0], 90)), 3), "rot_med": round(float(np.median(a[:, 1])), 1)})
        if o["posed"]:
            a = err(len(fj["frames"]) - 1, Tp[max(o["posed"])])
            r["final"] = {"add": round(float(a[0]), 3), "rot": round(float(a[1]), 1)}
        print(json.dumps(r), flush=True)
    for name in args.maps:
        xyz, frm = load(O / name)
        res = {"map": name}
        for u, g in gt.items():
            trail = sum(int(inside(xyz[frm == t], g["T"][t], g["box"]).sum()) for t in np.flatnonzero(g["speed"] > 0.05))
            t0 = g["segments"][0][0]
            start = inside(xyz, g["T"][0], g["box"])
            res[g["name"]] = {"trail": trail, "start_place_before": int((start & (frm < t0)).sum()),
                              "start_place_after": int((start & (frm >= t0)).sum())}
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_move")
    ap.add_argument("--maps", nargs="*", default=["Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_map",
                                                  "Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_move"])
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="move")
    ap.add_argument("--stitch", default="stitch", help="object_stitch.py tag ('' = skip)")
    main(ap.parse_args())
