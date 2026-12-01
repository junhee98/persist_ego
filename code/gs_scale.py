"""Make a DA3 run's per-frame depth scales mutually consistent with Gaussians that only move along their rays.

Every frame's depth becomes pixel-aligned Gaussians (every --stride-th pixel of its valid, static pixels: dynamic-prompt
masks and appeared pixels of --mask_run are left out): mean = camera centre + s_g * depth * ray, isotropic size =
s_g * depth / fx * --stride (a disk facing its camera, --flat thick), the pixel's colour, fixed opacity. The only
learnt parameters are the log scales s_g, one
per group of frames (--group frame: per frame, e.g. per-view DA3; --group step: frames inferred in the same DA3 window
step share one). Each step renders a random frame t from the Gaussians of the other frames within --window of it
(gsplat, expected depth) and minimizes |rendered depth - s_t * depth_t| / (s_t * depth_t), capped at --clip
(+ --w_rgb * L1 colour) on t's valid static pixels; neighbouring windows chain the scales together; the
mean log scale is pinned at 0. The DA3 shapes are never changed, only how far along its rays each group sits.
Writes output/<out>/ in the DA3 layout with the rescaled depth (and the input's image, K, conf, poses) plus
da3/scale_eval.json: the scales and depth error vs --gt_run (AbsRel, share within 5 / 10 %, raw and after one global
scale) for the input and the rescaled depth, every 5th frame, valid static pixels.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from export_viewer import load_valid_mask
from gs_refine import depth_metrics, dynamic_masks

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504


def quat_z_to(d):
    """wxyz rotations taking +z to the directions d (N, 3)."""
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    axis = np.stack([-d[:, 1], d[:, 0], np.zeros(len(d))], 1)          # z x d
    s = np.linalg.norm(axis, axis=1)
    ang = np.arctan2(s, d[:, 2])
    axis = axis / np.maximum(s, 1e-9)[:, None]
    return np.concatenate([np.cos(ang / 2)[:, None], axis * np.sin(ang / 2)[:, None]], 1)


def main(args):
    from gsplat import rasterization
    dev = "cuda"
    out_root = Path(args.output)
    drun, grun, mrun = Path(args.depth_run), out_root / args.gt_run, out_root / args.mask_run
    c2w = np.loadtxt(drun / "da3/camera_poses.txt").reshape(-1, 4, 4).astype(np.float32)
    n = len(c2w)
    valid = load_valid_mask(drun / "valid_mask.png", S, S)
    use = [valid & ~d for d in dynamic_masks(mrun, args.dyn_src, args.change, n, args.dilate)]
    # groups of frames sharing a scale
    if args.group == "step":
        steps = json.load(open(drun / "da3/run.json"))["steps"]
        grp = np.zeros(n, np.int64)
        for g, st in enumerate(steps):
            a, b = st["new"]
            grp[a:b + 1] = g
    else:
        grp = np.arange(n)
    n_grp = int(grp.max()) + 1
    # pixel-aligned Gaussians
    gv, gu = np.mgrid[args.stride // 2:S:args.stride, args.stride // 2:S:args.stride]
    cen, ray, dep, col, size, src, quat = [], [], [], [], [], [], []
    imgs, deps, Ks = [], [], []
    for t in range(n):
        z = np.load(drun / f"da3/results_output/frame_{t}.npz")
        D, K, img = z["depth"].astype(np.float32), z["intrinsics"].astype(np.float32), z["image"]
        imgs.append(img); deps.append(D); Ks.append(K)
        m = use[t][gv, gu] & (D[gv, gu] > 0)
        u, v, d = gu[m].astype(np.float32), gv[m].astype(np.float32), D[gv, gu][m]
        r_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], 1)
        ray.append(r_cam @ c2w[t, :3, :3].T); cen.append(np.repeat(c2w[t:t + 1, :3, 3], len(u), 0))
        dep.append(d); col.append(img[gv, gu][m] / 255.0); size.append(d / K[0, 0] * args.stride * 0.7)
        src.append(np.full(len(u), t)); quat.append(quat_z_to(ray[-1]))
    T = lambda a, dt=torch.float32: torch.tensor(np.concatenate(a), dtype=dt, device=dev)
    cen, ray, dep, col, size, src, quat = T(cen), T(ray), T(dep), T(col), T(size), T(src, torch.long), T(quat)
    gsrc = torch.tensor(grp, device=dev)[src]
    print(f"{len(dep)} Gaussians from {n} frames, {n_grp} scale groups", flush=True)
    opac = torch.full((len(dep),), args.opacity, device=dev)
    log_s = torch.zeros(n_grp, device=dev, requires_grad=True)
    opt = torch.optim.Adam([log_s], lr=args.lr)
    imgs_t = torch.tensor(np.stack(imgs), device=dev).float() / 255.0
    deps_t = torch.tensor(np.stack(deps), device=dev)
    Ks_t = torch.tensor(np.stack(Ks), device=dev)
    w2c = torch.linalg.inv(torch.tensor(c2w, device=dev))
    masks = torch.tensor(np.stack(use), device=dev)
    grp_t = torch.tensor(grp, device=dev)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for step in range(args.iters):
        t = int(rng.integers(n))
        s = torch.exp(log_s)[gsrc]
        dt = (src - t).abs()                                   # other frames' Gaussians, recent / upcoming ones only
        keep = (dt > args.exclude) & (dt <= args.window)      # (far frames: other rooms, larger splats, more errors)
        means = cen[keep] + (s * dep)[keep, None] * ray[keep]
        sc = (s * size)[keep, None] * torch.tensor([1.0, 1.0, args.flat], device=dev)   # disks facing their camera
        out, alpha, _ = rasterization(means, quat[keep], sc, opac[keep], col[keep], w2c[t:t + 1], Ks_t[t:t + 1], S, S,
                                      render_mode="RGB+ED", near_plane=0.05)
        out, alpha = out[0], alpha[0, ..., 0]
        st = torch.exp(log_s[grp_t[t]])
        Dt = deps_t[t] * st
        m = masks[t] & (deps_t[t] > 0) & (alpha > 0.5)
        if m.sum() < 100:
            continue
        l_d = ((out[..., 3] - Dt).abs() / Dt.clamp(min=0.1)).clamp(max=args.clip)[m].mean()   # outliers capped
        l_c = (out[..., :3] - imgs_t[t]).abs()[m].mean()
        loss = l_d + args.w_rgb * l_c + 10.0 * log_s.mean() ** 2
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 500 == 0:
            sv = torch.exp(log_s).detach().cpu().numpy()
            print(f"step {step + 1}/{args.iters}: depth {l_d.item():.4f} rgb {l_c.item():.4f} scales p5/50/95 "
                  f"{np.percentile(sv, [5, 50, 95]).round(3)} {time.time() - t0:.0f}s", flush=True)
    # outputs + evaluation
    scales = torch.exp(log_s).detach().cpu().numpy()[grp]
    run_out = out_root / args.out
    (run_out / "da3/results_output").mkdir(parents=True, exist_ok=True)
    for f in ("valid_mask.png", "frames"):
        if not (run_out / f).exists():
            (run_out / f).symlink_to((drun / f).resolve())
    np.savetxt(run_out / "da3/camera_poses.txt", c2w.reshape(n, 16))
    for f in ("chunks.json", "run.json"):
        if (drun / "da3" / f).exists():
            (run_out / "da3" / f).write_text((drun / "da3" / f).read_text())
    P, I, G, M = [], [], [], []
    for t in range(n):
        z = dict(np.load(drun / f"da3/results_output/frame_{t}.npz"))
        z["depth"] = (z["depth"] * scales[t]).astype(np.float32)
        np.savez_compressed(run_out / f"da3/results_output/frame_{t}.npz", **z)
        if t % 5 == 0:
            g = np.load(grun / f"da3/results_output/frame_{t}.npz")["depth"]
            P.append(z["depth"]); I.append(deps[t]); G.append(g); M.append(use[t] & (g > 0) & (deps[t] > 0))
    P, I, G, M = map(np.stack, (P, I, G, M))
    gs = lambda X: float(np.median(G[M] / X[M]))
    res = {"params": vars(args), "train_sec": time.time() - t0, "n_gaussians": int(len(dep)),
           "depth": {k: dict(zip(["absrel", "within5", "within10"], depth_metrics(X, G, M))) | {"global_scale": gs(X)} |
                     dict(zip(["absrel_gs", "within5_gs", "within10_gs"], depth_metrics(X, G, M, gs(X))))
                     for k, X in (("rescaled", P), ("input", I))},
           "scales": scales.round(4).tolist()}
    json.dump(res, open(run_out / "da3/scale_eval.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("params", "scales")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth_run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--gt_run", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth")
    ap.add_argument("--mask_run", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_hold")
    ap.add_argument("--dyn_src", default="sam_on5_dyn")
    ap.add_argument("--change", default="da3")
    ap.add_argument("--dilate", type=int, default=4)
    ap.add_argument("--group", default="frame", choices=["frame", "step"])
    ap.add_argument("--stride", type=int, default=8, help="one Gaussian per stride x stride pixels")
    ap.add_argument("--exclude", type=int, default=0, help="frames within this of the target are not rendered (0 = only itself)")
    ap.add_argument("--window", type=int, default=30, help="only frames within this of the target are rendered")
    ap.add_argument("--flat", type=float, default=0.05, help="Gaussian thickness along its ray (fraction of its size)")
    ap.add_argument("--clip", type=float, default=0.2, help="relative depth error capped at this (robust loss)")
    ap.add_argument("--opacity", type=float, default=0.9)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--w_rgb", type=float, default=0.2)
    main(ap.parse_args())
