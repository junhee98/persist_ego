"""EgoLifter-style open-world 3D instance detection (their Table 2) for our linked ids: mIoU of 3D boxes of static objects.

EgoLifter (eval_query_3dbox.py, query_type 2davg): per static GT object (transforms.json static_instances_ids) with a
3D box query (3dbox_query.json), the query is up to 5 pixels on the object (2dseg_query_sample.json, images in time
order); the Gaussians whose feature is near the query's form an axis-aligned box in the object's frame, scored by IoU
with the GT box; the feature threshold is the one maximizing IoU (oracle).
Here: each query pixel is mapped to our frame (nearest timestamp; crop + clockwise rotation) and reads our id there; the
object is the most frequent id (none: IoU 0). Its 3D points give the box:
  --source map    the cleaned 3D instance map (inst3d_map.py: sam31/<tag>/map3d.npz)
  --source cloud  every viewer cloud point labelled with that id (viewer/inst3d/<tag>, export_inst3d.py)
--query map reads the query pixel's id from the map instead (the pixel's 3D point -> nearest owned voxel), as EgoLifter
queries its 3D Gaussians rather than 2D masks.
Reported: mIoU over all queried static objects (misses count 0), over found ones, and an oracle version picking per
object the best symmetric trim of its points' extent (0-20 % per side, the analogue of EgoLifter's best threshold).
Writes sam31/<tag>/eval_3dbox_<source>.json.
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image

PERSIST_EGO = Path(__file__).resolve().parents[1]
ROT90 = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
TRIMS = [0, 0.01, 0.02, 0.05, 0.1, 0.2]


def box_iou(a, b):
    lo, hi = np.maximum(a[:3], b[:3]), np.minimum(a[3:], b[3:])
    inter = np.prod(np.maximum(hi - lo, 0))
    va, vb = np.prod(a[3:] - a[:3]), np.prod(b[3:] - b[:3])
    return float(inter / (va + vb - inter)) if va + vb - inter > 0 else 0.0


def main(args):
    run = Path(args.output) / args.name
    fj = json.load(open(run / "frames/frames.json"))
    seq = Path(args.dataset) / fj["seq"]
    tfj = json.load(open(seq / "transforms.json"))
    tf = {f["image_path"]: f for f in tfj["frames"]}
    static = set(tfj["static_instances_ids"])
    boxes = json.load(open(seq / "3dbox_query.json"))
    samples = json.load(open(seq / "2dseg_query_sample.json"))
    x0, y0, x1, y1 = fj["crop_box"]
    ts = np.array([f["timestamp"] for f in fj["frames"]], np.int64)
    w = np.linalg.inv(np.array(tf[fj["frames"][0]["src_image"]]["transform_matrix"]) @ ROT90.T)   # scene -> our world
    tag = run / "sam31" / args.tag / "merged"
    cache = {}
    if args.query == "map":                                   # answer queries from the 3D map, not the 2D id images
        from scipy.spatial import cKDTree
        from export_viewer import unproject
        zm = np.load(run / "sam31" / args.tag / f"{args.map}.npz")
        tree, map_ids, vox = cKDTree(zm["centres"]), zm["ids"], float(zm["voxel"])
        c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)

    def id_at(img_path, row, col):
        t = int(np.argmin(np.abs(ts - tf[img_path]["timestamp"])))
        if abs(int(ts[t]) - tf[img_path]["timestamp"]) > args.max_dt_ns:
            return None
        r, c = row - y0, col - x0
        if not (0 <= r < y1 - y0 and 0 <= c < x1 - x0):
            return None                                       # outside our crop
        if args.query == "map":
            if t not in cache:
                z = np.load(run / f"da3/results_output/frame_{t}.npz")
                cache[t] = unproject(z["depth"], z["intrinsics"], c2w[t])
            X = cache[t]; s = X.shape[0] / (y1 - y0)
            d, j = tree.query(X[int(c * s), int(((y1 - y0) - 1 - r) * s)], distance_upper_bound=args.q_radius * vox)
            return int(map_ids[j]) if np.isfinite(d) else 0
        if t not in cache:
            cache[t] = np.array(Image.open(tag / f"ids/{t:06d}.png"))
        return int(cache[t][c, (y1 - y0) - 1 - r])           # clockwise rotation: (r, c) -> (c, h - 1 - r)

    # query ids: up to 5 samples per object, images in time order
    per = collections.defaultdict(list)
    for img in sorted(samples, key=lambda p: tf[p]["timestamp"]):
        for iid, q in samples[img].items():
            if len(per[iid]) < args.n_samples:
                i = id_at(img, *q["query_point"])
                if i is not None:
                    per[iid].append(i)
    # our 3D points per id
    if args.source == "map":
        z = np.load(run / "sam31" / args.tag / f"{args.map}.npz")
        P_all, I_all = z["centres"].astype(np.float64), z["ids"]
        alias = dict(z["alias"].tolist()) if "alias" in z else {}
        per = {k: [alias.get(i, i) for i in v] for k, v in per.items()}   # merged ids read as their root
    else:
        V = run / "viewer"; meta = json.load(open(V / "meta.json"))
        P_all = np.concatenate([np.fromfile(V / f"pcd/chunk_{c['id']:02d}.xyz", np.float32).reshape(-1, 3) for c in meta["chunks"]]).astype(np.float64)
        I_all = np.concatenate([np.fromfile(V / f"inst3d/{args.tag}/chunk_{c['id']:02d}.ids", np.uint16) for c in meta["chunks"]]).astype(np.int64)
    order = np.argsort(I_all, kind="stable"); I_s = I_all[order]
    rows = []
    for iid, q in boxes.items():
        if int(iid) not in static:
            continue
        ids = [i for i in per.get(iid, []) if i > 0]
        aabb = np.array(q["gt_aabb_object"])[[0, 2, 4, 1, 3, 5]]
        row = {"gt": iid, "n_samples": len(per.get(iid, [])), "id": None, "iou": 0.0, "iou_oracle": 0.0}
        if ids:
            i = collections.Counter(ids).most_common(1)[0][0]
            a, b = np.searchsorted(I_s, i), np.searchsorted(I_s, i, side="right")
            P = P_all[order[a:b]]
            row["id"] = i
            if len(P):
                T = np.linalg.inv(w @ np.array(q["gt_T_scene_object"]))
                Po = P @ T[:3, :3].T + T[:3, 3]
                ious = [box_iou(np.r_[np.quantile(Po, tr, 0), np.quantile(Po, 1 - tr, 0)], aabb) for tr in TRIMS]
                row.update(iou=ious[0], iou_oracle=max(ious), n_points=int(len(P)))
        rows.append(row)
    found = [r for r in rows if r["id"]]
    res = {"tag": args.tag, "source": args.source, "n_static_queried": len(rows), "n_found": len(found),
           "mIoU_all": float(np.mean([r["iou"] for r in rows])), "mIoU_found": float(np.mean([r["iou"] for r in found])),
           "mIoU_all_oracle": float(np.mean([r["iou_oracle"] for r in rows])),
           "mIoU_found_oracle": float(np.mean([r["iou_oracle"] for r in found])), "objects": rows}
    json.dump(res, open(run / "sam31" / args.tag / f"eval_3dbox_{args.source if args.source == 'cloud' else args.map}{'_qmap' if args.query == 'map' else ''}.json", "w"), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "objects"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_hold")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--tag", default="dk3_final")
    ap.add_argument("--source", default="map", choices=["map", "cloud"])
    ap.add_argument("--map", default="map3d", help="--source map: sam31/<tag>/<map>.npz")
    ap.add_argument("--query", default="2d", choices=["2d", "map"], help="read query pixels' ids from the 2D id images or the 3D map (pixel -> 3D point -> nearest owned voxel)")
    ap.add_argument("--q_radius", type=float, default=2.0, help="--query map: nearest owned voxel within this many voxel sizes")
    ap.add_argument("--n_samples", type=int, default=5)
    ap.add_argument("--max_dt_ns", type=int, default=60_000_000, help="a query image must have one of our frames this close")
    main(ap.parse_args())
