"""A dynamic object of the scene video (merge_scene.py) as canonical 3D Gaussians + one rigid pose per frame.

Observations: the frames where the object's id covers >= --min_px pixels (working resolution); other dynamic ids,
people and the wearer's body are ignored in the silhouette loss (they may cover the object).
1 segments   a sighting is still when the object is neither moving (dyn_text_track.py's moving list: mask mostly dynamic
             pixels) nor held (its mask touches a hand / person of the scene video in 2D and depth: a held object need
             not show motion, a thin spoon stirring stays mostly still in pixels); still segments are runs of still
             sightings (gaps <= --max_gap), >= --min_still sightings.
2 canonical  from the longest still segment (one pose for many views): its fused DA3 points (in the masks) give the
             Gaussians, fitted with the pose fixed: L1 RGB and |depth - DA3| / DA3 in the mask, silhouette (alpha vs mask).
3 chain      outward from that segment, forwards and backwards in time, each sighting from its predecessor by the object's
             motion between them (RAFT flow in the mask + both depths, trimmed Kabsch); entering a still segment the
             chained pose is re-anchored by local ICP of the segment's fused points to the model and refined by
             rendering (the 24 cube rotations only when the chain lost its correspondences on the way).
4 rounds     (--rounds) shape <-> placement: the poses fixed, the points of the still segments the model fits (ICP residual
             <= --fuse_res: a wrongly placed segment would add a ghost surface) join the canonical model (the sides the
             base segment did not see) and it is refitted over those segments' sightings; then 3 again.
Writes output/<run>/gsdyn/<id>/object.npz (canonical Gaussians, frames, poses object->world) and path.json; on ADT
(--eval_gt): the object's GT instance (the majority GT id under its masks; diagnosis only) and the errors of the
displacement and of the rotation relative to the reference frame (GT world aligned by the camera centres)."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from export_viewer import unproject, voxel_select
from gs_object import icp, se3_exp

PERSIST_EGO = Path(__file__).resolve().parents[1]
C0_SH = 0.28209479177387814


def gt_eval(run, obs_frames, poses, ref, gid):
    fj = json.load(open(run / "frames/frames.json")); seq = next((PERSIST_EGO / "dataset").glob(f"*/processed/{fj['seq']}"))
    tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    q = np.array([np.array(tf[f["src_image"]]["transform_matrix"])[:3, 3] for f in fj["frames"]])
    p = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)[:, :3, 3]
    mq, mp = q.mean(0), p.mean(0); U, D, Vt = np.linalg.svd((p - mp).T @ (q - mq) / len(q))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt
    g = [(int(r["timestamp[ns]"]), [float(r[f"t_wo_{a}[m]"]) for a in "xyz"], [float(r[f"q_wo_{a}"]) for a in "xyzw"])
         for r in csv.DictReader(open(seq / "scene_objects.csv")) if int(r["object_uid"]) == gid and int(r["timestamp[ns]"]) >= 0]
    gts = np.array([a for a, _, _ in g]); ts = np.array([f["timestamp"] for f in fj["frames"]])
    def G(t):
        k = int(np.argmin(np.abs(gts - ts[t]))); T = np.eye(4)
        T[:3, :3] = R @ Rotation.from_quat(g[k][2]).as_matrix(); T[:3, 3] = R @ (np.array(g[k][1]) - mq) + mp
        return T
    Gr = G(ref); dT, dR = {}, {}
    for t in obs_frames:
        Gt = G(t); rel_gt = Gt @ np.linalg.inv(Gr); rel = poses[t] @ np.linalg.inv(poses[ref])
        c = poses[ref][:3, 3]                               # displacement of the object's reference-frame centre
        dT[t] = float(np.linalg.norm((rel[:3, :3] @ c + rel[:3, 3]) - (rel_gt[:3, :3] @ c + rel_gt[:3, 3])))
        dR[t] = float(np.degrees(Rotation.from_matrix(rel[:3, :3] @ rel_gt[:3, :3].T).magnitude()))
    travel = max(np.linalg.norm(G(t)[:3, 3] - Gr[:3, 3]) for t in obs_frames)
    return {"gt_travel_m": float(travel), "disp_err_median": float(np.median(list(dT.values()))), "disp_err_p90": float(np.percentile(list(dT.values()), 90)),
            "rot_err_median_deg": float(np.median(list(dR.values()))), "rot_err_p90_deg": float(np.percentile(list(dR.values()), 90))}, dT, dR


def main(args):
    from gsplat import rasterization
    dev = "cuda"; run = Path(args.output) / args.name; sd = run / "scene" / args.scene
    info = {int(k): v for k, v in json.load(open(sd / "scene.json"))["ids"].items()}
    other_dyn = [i for i, v in info.items() if v.get("kind", "static") != "static" and i != args.id]
    bodies = [i for i, v in info.items() if v.get("kind") in ("person", "own_body")]
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4).astype(np.float32); n = len(c2w)
    W = Image.open(run / "frames/000000.jpg").size[0]
    dd = run / "dyn" / json.load(open(sd / "scene.json"))["params"]["dyn"]
    obs, moving = {}, {}
    for t in range(n):
        ids = np.array(Image.open(sd / f"ids/{t:06d}.png")).astype(np.int64); S = ids.shape[0]
        m = ids == args.id
        if m.sum() < args.min_px:
            continue
        z = np.load(run / f"da3/results_output/frame_{t}.npz"); P = unproject(z["depth"], z["intrinsics"], c2w[t])[m & (z["depth"] > 0)]
        if len(P) >= 50:
            obs[t] = dict(mask=m, ign=np.isin(ids, other_dyn), P=P, K=z["intrinsics"].astype(np.float32), D=z["depth"].astype(np.float32))
            body = np.isin(ids, bodies); D_ = z["depth"]
            band = ndimage.binary_dilation(m, iterations=args.touch) & body & (D_ > 0)
            held = bool(band.sum() >= 5 and abs(np.median(D_[band]) - np.median(D_[m & (D_ > 0)])) < args.touch_m)
            moving[t] = held or (args.id - 10000) in set(np.load(dd / f"frame_{t:06d}.npz")["moving"].tolist())
    Fr = sorted(obs); cen = {t: np.median(obs[t]["P"], 0) for t in Fr}
    segs, cur = [], []
    for t in Fr:
        if moving[t] or (cur and t - cur[-1] > args.max_gap):
            if cur:
                segs.append(cur)
            cur = []
        if not moving[t]:
            cur.append(t)
    if cur:
        segs.append(cur)
    still = [g for g in segs if len(g) >= args.min_still]; in_still = {t for g in still for t in g}
    if not still:
        print(f"id {args.id}: no still segment of >= {args.min_still} sightings", flush=True); return
    base = max(still, key=len)
    print(f"id {args.id} ({info[args.id]['name']}): {len(Fr)} frames, still " + ", ".join(f"{g[0]}-{g[-1]} ({len(g)})" for g in still)
          + f"; moving / short {len(Fr) - len(in_still)}", flush=True)
    fused = lambda g: np.concatenate([obs[t]["P"] for t in g])
    Qb = fused(base); c0 = np.median(Qb, 0); T_base = np.eye(4); T_base[:3, 3] = c0
    cols = np.concatenate([np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB").resize((S, S), Image.BILINEAR))[obs[t]["mask"] & (obs[t]["D"] > 0)] / 255.0 for t in base])
    pts = Qb - c0; k = voxel_select(pts, args.voxel); pts, cols = pts[k], cols[k]; N = len(pts)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(pts, dtype=torch.float32, device=dev)),
        "scales": torch.nn.Parameter(torch.full((N, 3), math.log(args.voxel * 0.7), device=dev)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.zeros(N, device=dev)),
        "sh0": torch.nn.Parameter(((torch.tensor(cols, dtype=torch.float32, device=dev) - 0.5) / C0_SH)[:, None])})
    opt = torch.optim.Adam([{"params": params["means"], "lr": 1e-4}, {"params": params["scales"], "lr": 5e-3}, {"params": params["quats"], "lr": 1e-3},
                            {"params": params["opacities"], "lr": 5e-2}, {"params": params["sh0"], "lr": 2.5e-3}], eps=1e-15)
    Ks = {t: torch.tensor(obs[t]["K"] * np.array([W / S, W / S, 1], np.float32)[:, None], device=dev) for t in Fr}
    C = {t: torch.tensor(c2w[t], device=dev) for t in Fr}
    up = lambda a: torch.tensor(np.array(Image.fromarray(a).resize((W, W), Image.NEAREST)), device=dev)
    data = {}
    def get(t):
        if t not in data:
            data[t] = (up(obs[t]["mask"]), up(obs[t]["ign"]), torch.tensor(np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")), device=dev).float() / 255.0,
                       F.interpolate(torch.tensor(obs[t]["D"], device=dev)[None, None], size=(W, W), mode="nearest")[0, 0])
            if len(data) > 300:
                data.pop(next(iter(data)))
        return data[t]
    def loss_at(t, T):
        out, alpha, _ = rasterization(params["means"], params["quats"] / params["quats"].norm(dim=1, keepdim=True), torch.exp(params["scales"]),
                                      torch.sigmoid(params["opacities"]), params["sh0"], (torch.linalg.inv(C[t]) @ T)[None], Ks[t][None], W, W,
                                      sh_degree=0, render_mode="RGB+ED", near_plane=0.05)
        out, alpha = out[0], alpha[0, ..., 0]; m, ign, gt, D = get(t)
        l_rgb = (out[..., :3].clamp(0, 1) - gt).abs()[m].mean()
        l_sil = F.binary_cross_entropy(alpha.clamp(1e-4, 1 - 1e-4), m.float(), reduction="none")[~ign].mean()
        dm = m & (D > 0) & (alpha > 0.5)
        l_d = ((out[..., 3] / alpha.clamp(min=1e-3) - D).abs() / D.clamp(min=0.1))[dm].mean() if dm.any() else 0 * l_rgb
        return l_rgb + args.w_sil * l_sil + args.w_depth * l_d
    Tb = torch.tensor(T_base, device=dev).float(); rng = np.random.default_rng(0)
    for step in range(args.iters):                         # 2 canonical model
        loss = loss_at(base[int(rng.integers(len(base)))], Tb); loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    for v in params.values():
        v.requires_grad_(False)
    st = {}
    def set_model():
        st["model"] = params["means"].detach().cpu().numpy()[torch.sigmoid(params["opacities"]).detach().cpu().numpy() > 0.3]; st["tree"] = cKDTree(st["model"])
    set_model()
    hyps = [R for perm in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0])
            for sg in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T for R in [np.eye(3)[perm] * sg[:, None]] if np.linalg.det(R) > 0]
    def refine(ts, T0, steps):
        xi = torch.zeros(1, 6, device=dev, requires_grad=True); o = torch.optim.Adam([xi], lr=args.pose_lr); T0t = torch.tensor(T0, device=dev).float()
        for k in range(steps):
            l = loss_at(ts[k % len(ts)], T0t @ se3_exp(xi)[0]); l.backward(); o.step(); o.zero_grad(set_to_none=True)
        with torch.no_grad():
            T = T0t @ se3_exp(xi)[0]; final = float(np.mean([loss_at(t, T).item() for t in ts[:5]]))
        return T.cpu().numpy(), final
    # 3+4 one chain outward from the base segment, forwards and backwards in time: each frame from its predecessor by
    #   the object's motion between them (RAFT flow in the mask + depth, trimmed Kabsch); entering a still segment the
    #   chained pose is re-anchored by local ICP of the segment's fused points to the model and refined by rendering
    #   (24 cube rotations only when the chain had no correspondences on the way in)
    fcache = next((f for f in (dd / "flow", dd.parent / "objects2" / "flow") if f.exists()), dd / "flow"); raft = {}
    def flow(a, b):                                         # flow a -> b at the working resolution
        f = fcache / f"{a}_{b}.npy"
        if f.exists():
            return np.load(f)
        if "fr" not in raft:
            from dyn_track import Frames
            raft["fr"] = Frames(run, S, None)
        return raft["fr"].flow(a, b)
    vv, uu = np.mgrid[0:S, 0:S]
    def motion(a, b):
        """Rigid M (world) with X_b = M X_a for the object's points (a, b sightings), or None."""
        fl = flow(b, a); m = obs[b]["mask"] & (obs[b]["D"] > 0)
        ua = np.round(uu + fl[..., 0]).astype(int); va = np.round(vv + fl[..., 1]).astype(int)
        ok = m & (ua >= 0) & (ua < S) & (va >= 0) & (va < S)
        ok[ok] &= obs[a]["mask"][va[ok], ua[ok]] & (obs[a]["D"][va[ok], ua[ok]] > 0)
        if ok.sum() < 30:
            return None
        Xb = unproject(obs[b]["D"], obs[b]["K"], c2w[b])[ok]; Xa = unproject(obs[a]["D"], obs[a]["K"], c2w[a])[va[ok], ua[ok]]
        keep = np.ones(len(Xa), bool)
        for _ in range(3):                                  # trimmed Kabsch
            ma, mb = Xa[keep].mean(0), Xb[keep].mean(0); U, _, Vt = np.linalg.svd((Xb[keep] - mb).T @ (Xa[keep] - ma))
            E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt
            r = np.linalg.norm(Xa @ R.T + (mb - R @ ma) - Xb, axis=1); keep = r <= np.quantile(r, 0.7)
        M = np.eye(4); M[:3, :3] = R; M[:3, 3] = mb - R @ ma
        return M
    seg_of = {t: g for g in still for t in g}; poses = {}; fit = {base[0]: 0.0}
    def anchor(g, T0, lost):
        Q = fused(g); Q = Q[voxel_select(Q, args.voxel)]
        starts = [np.linalg.inv(T0)]
        if lost:
            cq = np.median(Q, 0)
            for R in hyps:
                Tq = np.eye(4); Tq[:3, :3] = R.T; Tq[:3, 3] = -R.T @ cq; starts.append(Tq)
        best = min((icp(Q, st["tree"], st["model"], T_) for T_ in starts), key=lambda x: x[1])
        T, l = refine(g, np.linalg.inv(best[0]), args.pose_steps)
        print(f"still {g[0]}-{g[-1]}: ICP {best[1]:.3f} m, loss {l:.3f}{' (lost: 24 starts)' if lost else ''}", flush=True)
        fit[g[0]] = best[1]
        return T
    def estimate():
        nonlocal poses
        poses = {t: T_base for t in base}
        for order in ([t for t in Fr if t > base[-1]], [t for t in Fr if t < base[0]][::-1]):
            prev, lost = (base[-1] if order and order[0] > base[-1] else base[0]), False
            for t in order:
                if t in poses:
                    prev = t; continue
                M = motion(prev, t) if abs(t - prev) <= args.max_gap else None
                if M is None:
                    lost = True; M = np.eye(4); M[:3, 3] = cen[t] - cen[prev]
                T0 = M @ poses[prev]
                if t in seg_of:                                 # a still segment: one anchored pose for all its frames
                    T = anchor(seg_of[t], T0, lost)
                    for u in seg_of[t]:
                        poses[u] = T
                    lost = False
                else:
                    poses[t] = refine([t], T0, args.pose_steps // 4)[0] if args.refine_moving else T0
                prev = t
        return poses
    poses = estimate()
    # 5 shape <-> placement: with the poses fixed the canonical model takes in every still segment's points (moved into
    #   the object frame by the inverse pose; only those > --voxel from the model: the sides the base segment did not
    #   see) and is refitted over all sightings; then the poses are estimated again with the completed model
    def seg_pts(g):
        P, Cl = [], []
        for t in g:
            mm = obs[t]["mask"] & (obs[t]["D"] > 0)
            img = np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB").resize((S, S), Image.BILINEAR))
            Ti = np.linalg.inv(poses[t]); P.append(obs[t]["P"] @ Ti[:3, :3].T + Ti[:3, 3]); Cl.append(img[mm] / 255.0)
        return np.concatenate(P), np.concatenate(Cl)
    for rnd in range(args.rounds):
        good = [g for g in still if fit.get(g[0], 1) <= args.fuse_res]   # only segments the model fits: a wrongly
        P, Cl = zip(*[seg_pts(g) for g in good]); P, Cl = np.concatenate(P), np.concatenate(Cl)   #   placed one adds a ghost
        k = voxel_select(P, args.voxel); P, Cl = P[k], Cl[k]
        far = cKDTree(params["means"].detach().cpu().numpy()).query(P)[0] > args.voxel; P, Cl = P[far], Cl[far]
        nN = len(P)
        params = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(torch.cat([params["means"].detach(), torch.tensor(P, dtype=torch.float32, device=dev)])),
            "scales": torch.nn.Parameter(torch.cat([params["scales"].detach(), torch.full((nN, 3), math.log(args.voxel * 0.7), device=dev)])),
            "quats": torch.nn.Parameter(torch.cat([params["quats"].detach(), torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(nN, 1)])),
            "opacities": torch.nn.Parameter(torch.cat([params["opacities"].detach(), torch.zeros(nN, device=dev)])),
            "sh0": torch.nn.Parameter(torch.cat([params["sh0"].detach(), ((torch.tensor(Cl, dtype=torch.float32, device=dev) - 0.5) / C0_SH)[:, None]]))})
        opt = torch.optim.Adam([{"params": params["means"], "lr": 1e-4}, {"params": params["scales"], "lr": 5e-3}, {"params": params["quats"], "lr": 1e-3},
                                {"params": params["opacities"], "lr": 5e-2}, {"params": params["sh0"], "lr": 2.5e-3}], eps=1e-15)
        Fg = [t for g in good for t in g]; Pt = {t: torch.tensor(poses[t], device=dev).float() for t in Fg}
        for step in range(args.iters):
            t = Fg[int(rng.integers(len(Fg)))]; loss = loss_at(t, Pt[t]); loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        for v in params.values():
            v.requires_grad_(False)
        set_model()
        print(f"round {rnd + 1}: {len(good)} of {len(still)} segments fit (ICP <= {args.fuse_res} m): +{nN} Gaussians ({len(params['means'])}), refitted over {len(Fg)} sightings", flush=True)
        poses = estimate()
    rest = [t for t in Fr if t not in seg_of]
    out = run / "gsdyn" / str(args.id); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "object.npz", means=params["means"].cpu().numpy(), quats=(params["quats"] / params["quats"].norm(dim=1, keepdim=True)).cpu().numpy(),
                        scales=torch.exp(params["scales"]).cpu().numpy(), opacity=torch.sigmoid(params["opacities"]).cpu().numpy(),
                        sh0=params["sh0"][:, 0].cpu().numpy(), frames=np.array(Fr), poses=np.stack([poses[t] for t in Fr]))
    res = {"id": args.id, "name": info[args.id]["name"], "frames": len(Fr), "still": [[g[0], g[-1], len(g)] for g in still], "moving": len(rest), "reference": base[0]}
    if args.eval_gt:
        from eval_sam31 import load_gt_mask
        fj = json.load(open(run / "frames/frames.json")); seq = next((PERSIST_EGO / "dataset").glob(f"*/processed/{fj['seq']}"))
        tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}; votes = {}
        for t in Fr[::5]:
            g_ = load_gt_mask(seq, tf[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 1); r = np.arange(S) * g_.shape[0] // S
            u, c = np.unique(g_[np.ix_(r, r)][obs[t]["mask"]], return_counts=True)
            for a, b in zip(u, c):
                votes[int(a)] = votes.get(int(a), 0) + int(b)
        gid = max(votes, key=votes.get); inst = json.load(open(seq / "instances.json"))
        res["gt"] = inst.get(str(gid), {}).get("instance_name", str(gid))
        ev, dT, dR = gt_eval(run, Fr, poses, base[0], gid); res.update(ev)
        seg_of = {t: f"still {g[0]}-{g[-1]}" for g in still for t in g}
        res["per_frame"] = {int(t): [round(dT[t], 4), round(dR[t], 1), seg_of.get(t, "moving")] for t in Fr}
        res["moving_frames_err"] = {"disp_median": float(np.median([dT[t] for t in rest])) if rest else None,
                                    "rot_median_deg": float(np.median([dR[t] for t in rest])) if rest else None}
        cen_rel = {t: np.eye(4) for t in Fr}                # baseline: the visible centre only (no rotation)
        for t in Fr:
            cen_rel[t][:3, 3] = cen[t] - cen[base[0]]
        ev_c, _, _ = gt_eval(run, Fr, {t: cen_rel[t] @ T_base for t in Fr}, base[0], gid)
        res["centre_baseline"] = {k: ev_c[k] for k in ("disp_err_median", "disp_err_p90")}
    json.dump(res, open(out / "path.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--scene", default="scene")
    ap.add_argument("--id", type=int, required=True, help="the object's scene id (10000 + dynamic id)")
    ap.add_argument("--min_px", type=int, default=200)
    ap.add_argument("--min_still", type=int, default=5)
    ap.add_argument("--max_gap", type=int, default=10)
    ap.add_argument("--voxel", type=float, default=0.008)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--pose_steps", type=int, default=120)
    ap.add_argument("--pose_lr", type=float, default=2e-3)
    ap.add_argument("--w_sil", type=float, default=0.5)
    ap.add_argument("--w_depth", type=float, default=0.3)
    ap.add_argument("--rounds", type=int, default=0, help="shape <-> placement rounds (0: off; seq114: fusing other segments helped the box only)")
    ap.add_argument("--fuse_res", type=float, default=0.008, help="m: ICP residual for a still segment to join the shape")
    ap.add_argument("--no_refine_moving", dest="refine_moving", action="store_false", help="keep the chained moving poses as they are (default: refined by rendering)")
    ap.add_argument("--touch", type=int, default=6, help="px: the object touching a hand / person is held")
    ap.add_argument("--touch_m", type=float, default=0.15, help="m: depth difference for touching")
    ap.add_argument("--eval_gt", action="store_true")
    main(ap.parse_args())
