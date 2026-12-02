"""A moved object as canonical 3D Gaussians + one rigid pose per frame (stage 2 after gs_refine.py's static scene).

Observations: the frames where the linker's id (--tag's final id map) covers >= --min_px pixels of the object.
1 poses, initial  the reference frame is the one with the largest mask; the canonical frame is the world frame shifted
                  to the object's centroid there. Every other frame's depth points (in its mask) are aligned to the model
                  by trimmed point-to-point ICP, frames in time order outward from the reference, each starting from its
                  neighbour's pose, the aligned points growing the model.
2 joint fit       canonical Gaussians (from the aligned points, --voxel cells) and a se(3) correction per frame are
                  optimized together by rendering the object alone: L1 RGB and |depth - DA3| / DA3 inside the mask,
                  silhouette (alpha vs mask, people pixels ignored).
Writes output/<out>/: object.npz (canonical Gaussians; poses: frame -> 4x4 object-to-world), path.json (per frame: the
canonical origin in the world, i.e. the object's path). With --eval_gt: the path vs ADT's object poses (diagnosis only):
the GT world is aligned to ours by the static objects' positions (similarity, Umeyama); errors are of the displacement
from the reference frame, so the object's origin convention does not matter.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree

from export_viewer import unproject, voxel_select

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504
C0_SH = 0.28209479177387814


def icp(src, dst_tree, dst, T0, iters=30, trim=0.8):
    """Rigid T (4x4) with dst ~ T src: trimmed point-to-point ICP from T0."""
    T = T0.copy()
    for _ in range(iters):
        p = src @ T[:3, :3].T + T[:3, 3]
        d, j = dst_tree.query(p)
        keep = d <= np.quantile(d, trim)
        a, b = p[keep], dst[j[keep]]
        ma, mb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((b - mb).T @ (a - ma))
        E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt))
        R = U @ E @ Vt
        dT = np.eye(4); dT[:3, :3] = R; dT[:3, 3] = mb - R @ ma
        T = dT @ T
        if np.linalg.norm(dT[:3, 3]) < 1e-4:
            break
    return T, float(np.median(d))


def se3_exp(xi):
    w, v = xi[:, :3], xi[:, 3:]
    th = w.norm(dim=1, keepdim=True).clamp(min=1e-8); k = w / th
    K = torch.zeros(len(xi), 3, 3, device=xi.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    R = torch.eye(3, device=xi.device)[None] + s * K + (1 - c) * (K @ K)
    T = torch.eye(4, device=xi.device).repeat(len(xi), 1, 1)
    T[:, :3, :3], T[:, :3, 3] = R, v
    return T


def gt_eval(run, frames, path, obj_name):
    """Path vs ADT's object poses (diagnosis only): ADT world -> ours by the camera centres (Umeyama; exact for GT-pose
    runs), then errors of the displacement from the reference frame (the object's origin convention cancels)."""
    fj = json.load(open(run / "frames/frames.json")); seq = PERSIST_EGO / "dataset/adt/processed" / fj["seq"]
    tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    inst = json.load(open(seq / "instances.json"))
    n = len(fj["frames"])
    q = np.array([np.array(tf[fj["frames"][t]["src_image"]]["transform_matrix"])[:3, 3] for t in range(n)])
    p = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)[:, :3, 3]
    mq, mp = q.mean(0), p.mean(0)
    U, D, Vt = np.linalg.svd((p - mp).T @ (q - mq) / n)
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt
    s = np.trace(np.diag(D) @ E) / ((q - mq) ** 2).sum(1).mean()
    uid = [u for u, v in inst.items() if v["instance_name"] == obj_name][0]
    g = np.array([(int(r["timestamp[ns]"]), float(r["t_wo_x[m]"]), float(r["t_wo_y[m]"]), float(r["t_wo_z[m]"]))
                  for r in csv.DictReader(open(seq / "scene_objects.csv")) if r["object_uid"] == uid and int(r["timestamp[ns]"]) >= 0])
    ts = np.array([f["timestamp"] for f in fj["frames"]])
    gp = {t: s * R @ (g[np.argmin(np.abs(g[:, 0] - ts[t])), 1:] - mq) + mp for t in frames}
    ref = path["reference"]
    err = {t: float(np.linalg.norm((np.array(path["frames"][str(t)]) - np.array(path["frames"][str(ref)])) - (gp[t] - gp[ref])))
           for t in frames}
    travel = max(np.linalg.norm(gp[t] - gp[ref]) for t in frames)
    return {"alignment_scale": float(s), "gt_travel_m": float(travel), "disp_err_m_median": float(np.median(list(err.values()))),
            "disp_err_m_p90": float(np.percentile(list(err.values()), 90)), "per_frame": err,
            "gt_path": {str(t): gp[t].round(4).tolist() for t in frames}}


def main(args):
    from gsplat import rasterization
    dev = "cuda"
    out_root = Path(args.output); run = out_root / args.name
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4).astype(np.float32)
    W = Image.open(run / "frames/000000.jpg").size[0]
    people = np.unpackbits(np.load(run / "ignore/people.npz")["masks"], axis=-1)[:, :, :S].astype(bool)
    obs = {}
    for t in range(len(c2w)):
        ids = np.array(Image.open(run / f"sam31/{args.tag}_final/merged/ids/{t:06d}.png"))
        m = np.array(Image.fromarray(ids == args.id).resize((S, S), Image.NEAREST))
        if m.sum() < args.min_px:
            continue
        z = np.load(run / f"da3/results_output/frame_{t}.npz")
        P = unproject(z["depth"], z["intrinsics"], c2w[t])[m & (z["depth"] > 0)]
        if len(P) >= 50:
            obs[t] = dict(mask=m, P=P, K=z["intrinsics"].astype(np.float32), D=z["depth"].astype(np.float32))
    F_ = sorted(obs)
    cen = {t: np.median(obs[t]["P"], 0) for t in F_}
    size = float(np.median([np.percentile(np.linalg.norm(obs[t]["P"] - cen[t], axis=1), 90) for t in F_]))
    # 1 still segments: runs of sightings (gaps <= --max_gap frames) where the object does not move in the image beyond
    #   what the camera's own motion explains: optical flow (DIS, frame t-1 -> t) minus the flow the depth and poses
    #   predict, its median in the mask vs the frame's spread (moving: >= --still_th x; depth noise does not enter)
    import cv2
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gray = lambda t: cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg"), cv2.IMREAD_GRAYSCALE), (S, S), interpolation=cv2.INTER_AREA)
    vv_, uu_ = np.mgrid[0:S, 0:S]
    moving = {}
    for t in F_:
        if t == 0:
            moving[t] = False; continue
        fl = dis.calc(gray(t), gray(t - 1), None)
        pc = unproject(obs[t]["D"], obs[t]["K"], c2w[t]) @ np.linalg.inv(c2w[t - 1])[:3, :3].T + np.linalg.inv(c2w[t - 1])[:3, 3]
        zz = np.maximum(pc[..., 2], 1e-6); Kp = obs[t]["K"]
        Rv = np.stack([fl[..., 0] - (pc[..., 0] / zz * Kp[0, 0] + Kp[0, 2] - uu_), fl[..., 1] - (pc[..., 1] / zz * Kp[1, 1] + Kp[1, 2] - vv_)], -1)
        okf = (obs[t]["D"] > 0) & (pc[..., 2] > 0.05)
        Rf = np.median(Rv[okf], 0); rf = max(float(np.median(np.linalg.norm(Rv[okf] - Rf, axis=1))), 0.5)
        mo = obs[t]["mask"] & okf
        moving[t] = bool(mo.sum() >= 30 and np.linalg.norm(np.median(Rv[mo], 0) - Rf) / rf >= args.still_th)
    segs, cur = [], []
    for t in F_:
        if moving[t] or (cur and t - cur[-1] > args.max_gap):
            if cur:
                segs.append(cur)
            cur = [] if moving[t] else [t]
            if moving[t]:
                segs.append([t])
        else:
            cur.append(t)
    if cur:
        segs.append(cur)
    still = [g for g in segs if len(g) >= args.min_still]
    carried = [t for g in segs if len(g) < args.min_still for t in g]
    base = max(still, key=len)
    print(f"id {args.id}: {len(F_)} frames, size {size:.2f} m, still segments " +
          ", ".join(f"{g[0]}-{g[-1]} ({len(g)})" for g in still) + f"; carried {len(carried)}", flush=True)
    fused = lambda g: np.concatenate([obs[t]["P"] for t in g])
    Qb = fused(base); c0 = np.median(Qb, 0)
    T_base = np.eye(4); T_base[:3, 3] = c0                  # canonical = the world at the longest still segment, at its centre
    # canonical Gaussians from the base segment's fused points
    cols = []
    for t in base:
        img = np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB").resize((S, S), Image.BILINEAR))
        cols.append(img[obs[t]["mask"] & (obs[t]["D"] > 0)] / 255.0)
    pts, cols = Qb - c0, np.concatenate(cols)
    keep = voxel_select(pts, args.voxel); pts, cols = pts[keep], cols[keep]
    N = len(pts)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(pts, dtype=torch.float32, device=dev)),
        "scales": torch.nn.Parameter(torch.full((N, 3), math.log(args.voxel * 0.7), device=dev)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.full((N,), 0.0, device=dev)),
        "sh0": torch.nn.Parameter(((torch.tensor(cols, dtype=torch.float32, device=dev) - 0.5) / C0_SH)[:, None]),
    })
    opt = torch.optim.Adam([{"params": params["means"], "lr": 1e-4}, {"params": params["scales"], "lr": 5e-3},
                            {"params": params["quats"], "lr": 1e-3}, {"params": params["opacities"], "lr": 5e-2},
                            {"params": params["sh0"], "lr": 2.5e-3}], eps=1e-15)
    Ks = {t: torch.tensor(obs[t]["K"] * np.array([W / S, W / S, 1], np.float32)[:, None], device=dev) for t in F_}
    C = {t: torch.tensor(c2w[t], device=dev) for t in F_}
    up = lambda a: torch.tensor(np.array(Image.fromarray(a).resize((W, W), Image.NEAREST)), device=dev)
    data = {}

    def get(t):                                            # mask, ignore, image, depth at W (cached)
        if t not in data:
            data[t] = (up(obs[t]["mask"]), up(people[t]), torch.tensor(np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")), device=dev).float() / 255.0,
                       F.interpolate(torch.tensor(obs[t]["D"], device=dev)[None, None], size=(W, W), mode="nearest")[0, 0])
        return data[t]

    def loss_at(t, T):
        """Rendering loss of the canonical Gaussians placed by T (object -> world, 4x4 tensor) in frame t."""
        out, alpha, _ = rasterization(params["means"], params["quats"] / params["quats"].norm(dim=1, keepdim=True),
                                      torch.exp(params["scales"]), torch.sigmoid(params["opacities"]), params["sh0"],
                                      (torch.linalg.inv(C[t]) @ T)[None], Ks[t][None], W, W, sh_degree=0,
                                      render_mode="RGB+ED", near_plane=0.05)
        out, alpha = out[0], alpha[0, ..., 0]
        m, ign, gt, D = get(t)
        l_rgb = (out[..., :3].clamp(0, 1) - gt).abs()[m].mean()
        l_sil = F.binary_cross_entropy(alpha.clamp(1e-4, 1 - 1e-4), m.float(), reduction="none")[~ign].mean()
        dm = m & (D > 0) & (alpha > 0.5)
        l_d = ((out[..., 3] / alpha.clamp(min=1e-3) - D).abs() / D.clamp(min=0.1))[dm].mean() if dm.any() else 0 * l_rgb
        return l_rgb + args.w_sil * l_sil + args.w_depth * l_d

    # 2 canonical model: the base segment's views, pose fixed
    Tb = torch.tensor(T_base, device=dev).float(); rng = np.random.default_rng(0)
    for step in range(args.iters):
        loss = loss_at(base[int(rng.integers(len(base)))], Tb)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % 1000 == 0:
            print(f"canonical step {step + 1}/{args.iters}: loss {loss.item():.4f}", flush=True)
    for v in params.values():
        v.requires_grad_(False)
    model = params["means"].cpu().numpy()[torch.sigmoid(params["opacities"]).cpu().numpy() > 0.3]
    tree = cKDTree(model)
    # rotation hypotheses: the 24 rotations of a cube
    hyps = []
    for perm in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]):
        for sg in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T:
            R = np.eye(3)[perm] * sg[:, None]
            if np.linalg.det(R) > 0:
                hyps.append(R)

    def refine(ts, T0, steps):
        """One pose for the frames ts (a still segment, or one carried frame), refined by rendering from T0."""
        xi = torch.zeros(1, 6, device=dev, requires_grad=True); o = torch.optim.Adam([xi], lr=args.pose_lr)
        T0t = torch.tensor(T0, device=dev).float()
        for k in range(steps):
            l = loss_at(ts[k % len(ts)], T0t @ se3_exp(xi)[0]); l.backward(); o.step(); o.zero_grad(set_to_none=True)
        with torch.no_grad():
            T = (T0t @ se3_exp(xi)[0]); final = float(np.mean([loss_at(t, T).item() for t in ts[:5]]))
        return T.cpu().numpy(), final

    poses, seg_of = {t: T_base for t in base}, {t: base[0] for t in base}
    # 3 other still segments: multi-start ICP of the segment's fused points to the model, then rendering
    for g in still:
        if g is base:
            continue
        Q = fused(g); Q = Q[voxel_select(Q, args.voxel)]; cq = np.median(Q, 0)
        best = None
        for R in hyps:
            Tw2o0 = np.eye(4); Tw2o0[:3, :3] = R.T; Tw2o0[:3, 3] = -R.T @ cq
            Tw2o, med = icp(Q, tree, model, Tw2o0)
            if best is None or med < best[1]:
                best = (Tw2o, med)
        T, l = refine(g, np.linalg.inv(best[0]), args.pose_steps)
        for t in g:
            poses[t], seg_of[t] = T, g[0]
        print(f"still {g[0]}-{g[-1]}: ICP residual {best[1]:.3f} m, rendering loss {l:.3f}", flush=True)
    # 4 carried frames: from the nearest known pose (shifted by the visible centre) or any of the 24 rotations, the one
    #   rendering best after a short refinement
    for t in carried:
        near = min(poses, key=lambda u: abs(u - t))
        cands = []
        Tn = poses[near].copy(); Tn[:3, 3] += cen[t] - cen[near]
        cands.append(Tn)
        for R in hyps:
            Th = np.eye(4); Th[:3, :3] = R; Th[:3, 3] = cen[t]
            cands.append(Th)
        with torch.no_grad():
            sc = [loss_at(t, torch.tensor(T, device=dev).float()).item() for T in cands]
        tries = [refine([t], cands[j], args.pose_steps // 2) for j in np.argsort(sc)[:3]]
        poses[t] = min(tries, key=lambda x: x[1])[0]; seg_of[t] = None
    Tfin = poses
    print(f"poses: {len(Tfin)} frames", flush=True)
    out_dir = out_root / args.out; out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "object.npz", means=params["means"].detach().cpu().numpy(),
                        quats=(params["quats"] / params["quats"].norm(dim=1, keepdim=True)).detach().cpu().numpy(),
                        scales=torch.exp(params["scales"]).detach().cpu().numpy(), opacity=torch.sigmoid(params["opacities"]).detach().cpu().numpy(),
                        sh0=params["sh0"][:, 0].detach().cpu().numpy(), colors=(params["sh0"][:, 0] * C0_SH + 0.5).clamp(0, 1).detach().cpu().numpy(),
                        frames=np.array(F_), poses=np.stack([Tfin[t] for t in F_]))
    ref = base[0]
    path = {"id": args.id, "reference": ref, "frames": {str(t): Tfin[t][:3, 3].round(4).tolist() for t in F_},
            "still_segments": [[g[0], g[-1], len(g)] for g in still], "carried": carried,
            "frames_centre": {str(t): cen[t].round(4).tolist() for t in F_}}
    if args.eval_gt:
        res = gt_eval(run, F_, path, args.eval_gt)
        res_c = gt_eval(run, F_, {"reference": ref, "frames": path["frames_centre"]}, args.eval_gt)
        path["gt_eval"] = {k: v for k, v in res.items() if k not in ("per_frame", "gt_path")}
        path["gt_eval_centre"] = {k: v for k, v in res_c.items() if k not in ("per_frame", "gt_path")}
        path["gt_err_per_frame"] = res["per_frame"]; path["gt_path"] = res["gt_path"]
        print(json.dumps({"poses": path["gt_eval"], "visible_centre": path["gt_eval_centre"]}, indent=1))
    json.dump(path, open(out_dir / "path.json", "w"))
    print(f"{N} canonical Gaussians, {len(F_)} poses -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run (depth, poses, frames, sam31/<tag>_final, ignore/people.npz)")
    ap.add_argument("--tag", default="lean5")
    ap.add_argument("--id", type=int, required=True, help="the object's final id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--min_px", type=int, default=300, help="mask pixels (504 grid) a frame needs")
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--iters", type=int, default=4000, help="canonical model steps")
    ap.add_argument("--pose_steps", type=int, default=150, help="rendering refinement steps per pose")
    ap.add_argument("--min_still", type=int, default=5, help="sightings a still segment needs")
    ap.add_argument("--max_gap", type=int, default=30, help="frames between sightings within one segment")
    ap.add_argument("--still_th", type=float, default=5.0, help="moving: residual flow in the mask >= this x the frame's spread")
    ap.add_argument("--pose_lr", type=float, default=2e-3)
    ap.add_argument("--w_sil", type=float, default=0.5)
    ap.add_argument("--w_depth", type=float, default=0.3)
    ap.add_argument("--eval_gt", default=None, help="ADT instance name of the object: evaluate the path (diagnosis only)")
    main(ap.parse_args())
