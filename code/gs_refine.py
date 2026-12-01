"""Depth-regularized 3D Gaussian Splatting over a DA3 run's frames (static scene only), optionally optimizing the poses.

Gaussians start from the run's depth (every --init_stride-th frame, every 4th pixel, 2 cm voxels) with the dynamic regions
left out: masks from dynamic prompts (sam_points.py --change: idx -1) and appeared pixels (change_detect.py) of
--mask_run, dilated. Each step renders one frame (gsplat, RGB + expected depth) and minimizes
  L1(RGB) + --w_depth * |rendered depth - s_t * DA3 depth| / DA3 depth
over valid, static pixels; s_t is a learnt per-frame depth scale (per-view DA3 is off by a different scale each frame).
With --pose_opt every frame's pose gets a learnt correction c2w <- c2w @ exp(se3) (starting from --pose_run's poses).
Gaussians are densified / pruned with gsplat's DefaultStrategy.
Writes output/<out>/ in the DA3 layout (da3/results_output/frame_%d.npz with the rendered depth, the run's image and K;
da3/camera_poses.txt = the optimized poses), so the rest of the pipeline can read it, da3/gaussians.npz (the model:
means, colours, opacities, scales; gs_to_viewer.py shows it as the viewer's cloud), plus da3/gs_eval.json:
  depth    rendered and input depth vs GT depth (--gt_run) on valid static pixels, every 5th frame: AbsRel and share
           within 5% / 10%, raw and after one global scale (a run without GT poses has its own metric scale)
  pose     (with --pose_run != GT) rotation error and Sim3-aligned centre error vs GT, before and after
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from export_viewer import load_valid_mask, unproject, voxel_select

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504


def load_frames(run, n):
    out = []
    for t in range(n):
        z = np.load(run / f"da3/results_output/frame_{t}.npz")
        out.append((z["image"], z["depth"].astype(np.float32), z["intrinsics"].astype(np.float32)))
    return out


def dynamic_masks(mask_run, dyn_src, change, n, dilate):
    """Per frame: dynamic-prompt masks | appeared pixels, dilated (504 x 504 bool)."""
    out = []
    for t in range(n):
        m = np.zeros((S, S), bool)
        z = np.load(mask_run / "sam_points" / dyn_src / f"frame_{t:06d}.npz")
        for k, i in enumerate(z["label_prompt"]):
            if z["idx"][i] < 0:
                m |= z["label"] == k + 1
        a = np.load(mask_run / "change" / change / f"frame_{t:06d}.npz")["appeared"]
        m |= np.kron(a, np.ones((2, 2), bool))
        out.append(ndimage.binary_dilation(m, iterations=dilate))
    return out


def se3_exp(xi):
    """(N, 6) [rotation vector, translation] -> (N, 4, 4)."""
    w, v = xi[:, :3], xi[:, 3:]
    th = w.norm(dim=1, keepdim=True).clamp(min=1e-8)
    k = w / th
    K = torch.zeros(len(xi), 3, 3, device=xi.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    R = torch.eye(3, device=xi.device)[None] + s * K + (1 - c) * (K @ K)
    T = torch.eye(4, device=xi.device).repeat(len(xi), 1, 1)
    T[:, :3, :3], T[:, :3, 3] = R, v
    return T


def umeyama(src, dst):
    """Similarity (s, R, t) with dst ~ s R src + t."""
    ms, md = src.mean(0), dst.mean(0)
    A, B = src - ms, dst - md
    U, D, Vt = np.linalg.svd(B.T @ A / len(src))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt
    s = np.trace(np.diag(D) @ E) / (A ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def pose_errors(c2w, gt):
    s, R, t = umeyama(c2w[:, :3, 3], gt[:, :3, 3])
    pos = np.linalg.norm((s * (R @ c2w[:, :3, 3].T).T + t) - gt[:, :3, 3], axis=1)
    Rr = np.einsum("ij,njk->nik", R, c2w[:, :3, :3])
    rel = np.einsum("nji,njk->nik", gt[:, :3, :3], Rr)
    ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return {"centre_err_m_mean": float(pos.mean()), "centre_err_m_median": float(np.median(pos)),
            "rot_err_deg_mean": float(ang.mean()), "rot_err_deg_median": float(np.median(ang)), "sim3_scale": float(s)}


def depth_metrics(pred, gt, mask, scale=1.0):
    p, g = pred[mask] * scale, gt[mask]
    r = np.abs(p - g) / g
    return float(r.mean()), float((r < 0.05).mean()), float((r < 0.10).mean())


def main(args):
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    dev = "cuda"
    out_root = Path(args.output)
    drun, prun = Path(args.depth_run), Path(args.pose_run or args.depth_run)
    grun, mrun = out_root / args.gt_run, out_root / args.mask_run
    n = len(np.loadtxt(drun / "da3/camera_poses.txt"))
    frames = load_frames(drun, n)
    c2w0 = np.loadtxt(prun / "da3/camera_poses.txt").reshape(-1, 4, 4).astype(np.float32)
    gt_c2w = np.loadtxt(grun / "da3/camera_poses.txt").reshape(-1, 4, 4)
    valid = load_valid_mask(drun / "valid_mask.png", S, S)
    dyn = dynamic_masks(mrun, args.dyn_src, args.change, n, args.dilate)
    use = [valid & ~d for d in dyn]                          # static, valid pixels
    # initial Gaussians
    pts, cols = [], []
    gv, gu = np.mgrid[2:S:4, 2:S:4]
    for t in range(0, n, args.init_stride):
        img, D, K = frames[t]
        m = use[t][gv, gu] & (D[gv, gu] > 0)
        X = unproject(D, K, c2w0[t])[gv, gu][m]
        pts.append(X); cols.append(img[gv, gu][m] / 255.0)
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    keep = voxel_select(pts, args.voxel)
    pts, cols = pts[keep], cols[keep]
    print(f"{len(pts)} initial Gaussians", flush=True)
    centres = c2w0[:, :3, 3]
    scene_scale = float(np.linalg.norm(centres - centres.mean(0), axis=1).max()) * 1.1
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(pts, dtype=torch.float32, device=dev)),
        "scales": torch.nn.Parameter(torch.full((len(pts), 3), math.log(args.voxel), device=dev)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(len(pts), 1)),
        "opacities": torch.nn.Parameter(torch.full((len(pts),), math.log(0.3 / 0.7), device=dev)),
        "colors": torch.nn.Parameter(torch.logit(torch.tensor(cols, dtype=torch.float32, device=dev).clamp(0.02, 0.98))),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(args.iters * 0.6), reset_every=3000,
                               refine_every=100, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)
    log_s = torch.zeros(n, device=dev, requires_grad=True)                   # per-frame depth scale
    xi = torch.zeros(n, 6, device=dev, requires_grad=True)                   # per-frame pose correction
    extra = [{"params": [log_s], "lr": 1e-3}] + ([{"params": [xi], "lr": args.pose_lr}] if args.pose_opt else [])
    opt_extra = torch.optim.Adam(extra)
    C0 = torch.tensor(c2w0, device=dev)
    imgs = torch.tensor(np.stack([f[0] for f in frames]), device=dev).float() / 255.0
    deps = torch.tensor(np.stack([f[1] for f in frames]), device=dev)
    Ks = torch.tensor(np.stack([f[2] for f in frames]), device=dev)
    masks = torch.tensor(np.stack(use), device=dev)
    rng = np.random.default_rng(0)
    t0 = time.time()

    def render(t, pose_grad=True):
        T = C0[t:t + 1] @ se3_exp(xi[t:t + 1]) if args.pose_opt else C0[t:t + 1]
        if not pose_grad:
            T = T.detach()
        out, alpha, info = rasterization(params["means"], params["quats"] / params["quats"].norm(dim=1, keepdim=True),
                                         torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
                                         torch.sigmoid(params["colors"]), torch.linalg.inv(T), Ks[t:t + 1], S, S,
                                         render_mode="RGB+ED", near_plane=0.05)
        return out[0], alpha[0, ..., 0], info

    for step in range(args.iters):
        t = int(rng.integers(n))
        out, alpha, info = render(t)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        m = masks[t]
        l_rgb = (out[..., :3] - imgs[t]).abs()[m].mean()
        D = deps[t]; dm = m & (D > 0) & (alpha > 0.5)
        l_d = ((out[..., 3] - torch.exp(log_s[t]) * D).abs() / D.clamp(min=0.1))[dm].mean() if dm.any() else 0 * l_rgb
        loss = l_rgb + args.w_depth * l_d + 1e-2 * log_s.mean() ** 2               # mean log scale pinned at 0
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=True)   # rasterization packs by default
        for o in optimizers.values():
            o.step(); o.zero_grad(set_to_none=True)
        opt_extra.step(); opt_extra.zero_grad(set_to_none=True)
        if (step + 1) % 1000 == 0:
            print(f"step {step + 1}/{args.iters}: rgb {l_rgb.item():.4f} depth {float(l_d):.4f} "
                  f"{len(params['means'])} Gaussians, {time.time() - t0:.0f}s", flush=True)
    # outputs + evaluation
    run_out = out_root / args.out
    (run_out / "da3/results_output").mkdir(parents=True, exist_ok=True)
    for f in ("valid_mask.png",):
        if not (run_out / f).exists():
            (run_out / f).symlink_to((drun / f).resolve())
    if not (run_out / "frames").exists():
        (run_out / "frames").symlink_to((drun / "frames").resolve())
    with torch.no_grad():
        np.savez_compressed(run_out / "da3/gaussians.npz", means=params["means"].cpu().numpy(),
                            colors=torch.sigmoid(params["colors"]).cpu().numpy(),
                            opacity=torch.sigmoid(params["opacities"]).cpu().numpy(),
                            scales=torch.exp(params["scales"]).cpu().numpy())
        c2w = (C0 @ se3_exp(xi)).cpu().numpy() if args.pose_opt else c2w0
        np.savetxt(run_out / "da3/camera_poses.txt", c2w.reshape(n, 16))
        json.dump(json.load(open(drun / "da3/chunks.json")), open(run_out / "da3/chunks.json", "w"))
        rend, inp, gts, msk = [], [], [], []
        for t in range(n):
            out, alpha, _ = render(t, pose_grad=False)
            Dr = torch.where(alpha > 0.5, out[..., 3], torch.zeros_like(alpha)).cpu().numpy()
            np.savez_compressed(run_out / f"da3/results_output/frame_{t}.npz", depth=Dr.astype(np.float32),
                                conf=(alpha.cpu().numpy() > 0.5).astype(np.float32), intrinsics=frames[t][2],
                                image=frames[t][0])
            if t % 5 == 0:
                G = np.load(grun / f"da3/results_output/frame_{t}.npz")["depth"]
                rend.append(Dr); inp.append(frames[t][1]); gts.append(G); msk.append(use[t] & (G > 0) & (Dr > 0) & (frames[t][1] > 0))
    R, I, G, M = map(np.stack, (rend, inp, gts, msk))
    gs = lambda P: float(np.median(G[M] / P[M]))          # one global scale (pose-free runs have their own)
    res = {"params": vars(args), "n_gaussians": len(params["means"]), "train_sec": time.time() - t0,
           "depth": {name: dict(zip(["absrel", "within5", "within10"], depth_metrics(P, G, M))) |
                     {"global_scale": gs(P)} | dict(zip(["absrel_gs", "within5_gs", "within10_gs"], depth_metrics(P, G, M, gs(P))))
                     for name, P in (("rendered", R), ("input_da3", I))},
           "depth_scales": torch.exp(log_s).detach().cpu().numpy().round(3).tolist()}
    if args.pose_opt or prun != grun:
        res["pose_before"] = pose_errors(c2w0.astype(np.float64), gt_c2w)
        res["pose_after"] = pose_errors(c2w.astype(np.float64), gt_c2w)
    json.dump(res, open(run_out / "da3/gs_eval.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("params", "depth_scales")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth_run", required=True, help="run dir with da3/results_output (depth, image, K)")
    ap.add_argument("--pose_run", default=None, help="run dir whose da3/camera_poses.txt start the poses (default depth_run)")
    ap.add_argument("--out", required=True, help="output run name (under --output)")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--gt_run", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth")
    ap.add_argument("--mask_run", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_hold")
    ap.add_argument("--dyn_src", default="sam_on5_dyn")
    ap.add_argument("--change", default="da3")
    ap.add_argument("--dilate", type=int, default=4)
    ap.add_argument("--init_stride", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--iters", type=int, default=15000)
    ap.add_argument("--w_depth", type=float, default=0.5)
    ap.add_argument("--pose_opt", action="store_true")
    ap.add_argument("--pose_lr", type=float, default=1e-4)
    main(ap.parse_args())
