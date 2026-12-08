"""EgoLifter's Table 2 (eval_query_3dbox.py, query_type 2davg, threshold_mode gt) for our 3DGS (gs_joint.py / gs_exp.py).

As EgoLifter: per queried object (3dbox_query.json; seg type from transforms.json static / dynamic ids) the query
feature is the mean of the rendered features at its query pixels in the first --n_query train images that have one
(2dseg_query_sample.json, EgoLifter's train split of the processed sequence, image order); the Gaussians whose feature
lies within a threshold of it give an axis-aligned box in the object's frame (gt_T_scene_object), scored by 3D IoU
with gt_aabb_object; the threshold is the best of 300 from 0 to the largest distance (oracle).
Ours: the query image's own camera (ADT pose, moved into our world by the camera centres' rigid fit) renders the
full raw 1408 frame (pinhole f = 460) with our model; Gaussians of dynamic objects stand at their pose nearest the
first frame (the boxes are those of the first timestamp). Writes <model dir>/table2.json."""
import argparse, json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from gs_compose import qmul

PERSIST_EGO = Path(__file__).resolve().parents[1]


def box_iou(a, b):                                          # (K, 6) xyzxyz vs (6,)
    lo, hi = np.maximum(a[:, :3], b[:3]), np.minimum(a[:, 3:], b[3:])
    inter = np.prod(np.clip(hi - lo, 0, None), 1); va = np.prod(np.clip(a[:, 3:] - a[:, :3], 0, None), 1); vb = np.prod(b[3:] - b[:3])
    return inter / np.maximum(va + vb - inter, 1e-12)


def main(args):
    from gsplat import rasterization
    dev = "cuda"; run = Path(args.output) / args.name; mdir = run / "gs" / args.model
    fj = json.load(open(run / "frames/frames.json")); seq = next((PERSIST_EGO / "dataset").glob(f"*/processed/{fj['seq']}"))
    tj = json.load(open(seq / "transforms.json")); frames = sorted([f for f in tj["frames"] if f["camera_name"] == "rgb"], key=lambda f: f["image_path"])
    static_ids, dyn_ids = set(tj["static_instances_ids"]), set(tj["dynamic_instances_idx"])
    n_all = len(frames); seen = np.arange(int(0.8 * n_all)); train = set(np.setdiff1d(seen, seen[::5]).tolist())   # EgoLifter's split
    order = [f["image_path"] for k, f in enumerate(frames) if k in train]
    # our world <- ADT world (rigid, camera centres)
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4); tf = {f["image_path"]: f for f in frames}
    q = np.array([np.array(tf[f["src_image"]]["transform_matrix"])[:3, 3] for f in fj["frames"]]); p = c2w[:, :3, 3]
    mq, mp = q.mean(0), p.mean(0); U, D, Vt = np.linalg.svd((p - mp).T @ (q - mq) / len(q))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt; A = np.eye(4); A[:3, :3] = R; A[:3, 3] = mp - R @ mq
    # Gaussians (objects at their pose nearest the first frame)
    g = np.load(mdir / "gaussians.npz"); ow = g["owner"].round().astype(int) if "owner" in g.files else np.zeros(len(g["means"]), int)
    xyz = g["means"].astype(np.float64).copy(); quat = g["quats"] / np.linalg.norm(g["quats"], axis=1, keepdims=True)
    for i in np.unique(ow[ow > 0]):
        z = np.load(run / f"gsdyn/{i}/object.npz"); T = z["poses"][int(np.argmin(z["frames"]))]; sel = ow == i
        xyz[sel] = g["means"][sel] @ T[:3, :3].T + T[:3, 3]
        quat[sel] = (Rotation.from_matrix(T[:3, :3]) * Rotation.from_quat(quat[sel][:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    feat = torch.tensor(g["feat"], dtype=torch.float32, device=dev)
    G = dict(means=torch.tensor(xyz, dtype=torch.float32, device=dev), quats=torch.tensor(quat, dtype=torch.float32, device=dev),
             scales=torch.exp(torch.tensor(g["scales"], dtype=torch.float32, device=dev)), opacities=torch.sigmoid(torch.tensor(g["opacities"], dtype=torch.float32, device=dev)))
    K = torch.tensor([[460.0, 0, 704.0], [0, 460.0, 704.0], [0, 0, 1]], device=dev)   # EgoLifter: cx = W / 2
    sq = json.load(open(seq / "2dseg_query_sample.json")); feats = {}
    with torch.no_grad():
        for im in order:
            if im not in sq or all(len(feats.get(i, [])) >= args.n_query for i in sq[im]):
                continue
            cam = A @ np.array(tf[im]["transform_matrix"])
            Fm = rasterization(colors=feat, viewmats=torch.linalg.inv(torch.tensor(cam, dtype=torch.float32, device=dev))[None], Ks=K[None],
                               width=1408, height=1408, near_plane=0.05, **G)[0][0]
            for i, qq in sq[im].items():
                u, v = qq["query_point_rel"]
                x0, y0, x1, y1 = fj["crop_box"]
                if args.in_crop and not (y0 <= u * 1408 < y1 and x0 <= v * 1408 < x1):
                    continue                                # diagnosis: only query pixels inside our crop
                if len(feats.setdefault(i, [])) < args.n_query:
                    feats[i].append(Fm[min(1407, round(u * 1408)), min(1407, round(v * 1408))].cpu().numpy())
    Q = json.load(open(seq / "3dbox_query.json")); F_ = g["feat"]; logs = []
    op_ok = 1 / (1 + np.exp(-g["opacities"])) >= args.min_opacity       # diagnosis: drop near-transparent Gaussians
    F_, xyz = F_[op_ok], xyz[op_ok]
    for i, qq in Q.items():
        if i not in feats:
            continue
        typ = "static" if int(i) in static_ids else "dynamic" if int(i) in dyn_ids else None
        T = A @ np.array(qq["gt_T_scene_object"]); xo = (xyz - T[:3, 3]) @ T[:3, :3]          # points in the object's frame
        gt = np.array(qq["gt_aabb_object"])[[0, 2, 4, 1, 3, 5]]
        d = np.linalg.norm(F_ - np.mean(feats[i], 0)[None], axis=1); ths = np.linspace(0, d.max(), 300)
        srt = np.argsort(d); ds = d[srt]; xs = xo[srt]                                         # boxes of growing prefixes
        cmin, cmax = np.minimum.accumulate(xs, 0), np.maximum.accumulate(xs, 0)
        k = np.searchsorted(ds, ths, side="left")                                              # points with d < th: first k
        boxes = np.where((k > 0)[:, None], np.concatenate([cmin[np.maximum(k - 1, 0)], cmax[np.maximum(k - 1, 0)]], 1), 0.0)
        logs.append({"id": int(i), "type": typ, "iou": float(box_iou(boxes, gt).max())})
    res = {k: float(np.mean([l["iou"] for l in logs if l["type"] == k])) for k in ("static", "dynamic") if any(l["type"] == k for l in logs)}
    res.update(n={k: sum(l["type"] == k for l in logs) for k in ("static", "dynamic")}, queried=len(Q), logs=logs)
    print(json.dumps({k: v for k, v in res.items() if k != "logs"}), flush=True)
    json.dump(res, open(mdir / f"table2{'_crop' if args.in_crop else ''}{'_op' if args.min_opacity else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--model", default="joint", help="gs/<model>/gaussians.npz")
    ap.add_argument("--n_query", type=int, default=5)
    ap.add_argument("--in_crop", action="store_true", help="diagnosis: only query pixels inside the run's crop")
    ap.add_argument("--min_opacity", type=float, default=0.0, help="diagnosis: Gaussians below this opacity are left out")
    main(ap.parse_args())
