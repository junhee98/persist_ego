"""Depth-regularized 3D Gaussian Splatting of a run's static scene, with EgoLifter's 3DGS training recipe.

Static pixels: valid (vignette) pixels minus the masks of the objects the linker saw move (--tag's moved_ids, its
<tag>_final id maps) and people / hands (ignore/people.npz, SAM 3 text detection), dilated by --dilate px.
Gaussians start from the run's depth on static pixels (every --init_stride-th frame, every 4th pixel, --voxel cells).
Each step renders one frame at the frames' resolution (gsplat, SH colours + expected depth) and minimizes
  (1 - --dssim) L1(RGB) + --dssim (1 - SSIM) + --w_depth |rendered depth - s_t * DA3 depth| / DA3 depth
over static pixels (s_t: a learnt per-frame depth scale). EgoLifter's recipe (conf/opt/vanilla30k.yaml): 30k steps,
position lr 1.6e-4 -> 1.6e-6 (x scene scale, exponential), SH degree +1 every 1000 steps up to 3, densify every 100
steps from 500 to 15k (grad 2e-4), opacity reset every 3000, lrs colour 2.5e-3 / opacity 5e-2 / scale 5e-3 / rotation 1e-3.
Frames t % --holdout == --holdout // 2 are held out (PSNR on their static pixels; 0 = train on all).
Writes output/<out>/: da3/gaussians.npz (means, quats, scales, opacity, sh0, shN, colors = SH DC as RGB), the DA3 layout
(da3/results_output with rendered depth, camera_poses.txt) and da3/gs_eval.json (PSNR, depth vs --gt_run if given).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from export_viewer import load_valid_mask, unproject, voxel_select

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504
C0_SH = 0.28209479177387814                                # SH DC basis value


def static_masks(run, tag, n, dilate, W):
    """Per frame (W x W bool): valid, not a moved object (tag's moved_ids), not a person / hand."""
    moved = json.load(open(run / f"sam31/{tag}_final/merged/tracks.json"))["moved_ids"]
    people = np.unpackbits(np.load(run / "ignore/people.npz")["masks"], axis=-1)[:, :, :S].astype(bool)
    valid = load_valid_mask(run / "valid_mask.png", W, W)
    out = []
    for t in range(n):
        ids = np.array(Image.open(run / f"sam31/{tag}_final/merged/ids/{t:06d}.png").resize((W, W), Image.NEAREST))
        dyn = np.isin(ids, moved) | np.array(Image.fromarray(people[t]).resize((W, W), Image.NEAREST))
        out.append(valid & ~ndimage.binary_dilation(dyn, iterations=dilate))
    return out


def full_frames(run, n, dilate, tag):
    """EgoLifter's view of the frames (--full): the processed 1408 px images, rotated like the run's frames, its valid
    mask and vignette; the run's crop (frames.json crop_box) sits at the centre, so K gets the crop offset; left-out
    masks (moved objects, people) and DA3 depth exist only inside the crop."""
    import gzip, csv
    fj = json.load(open(run / "frames/frames.json")); seq = PERSIST_EGO / "dataset/adt/processed" / fj["seq"]
    rot = lambda a: np.ascontiguousarray(np.rot90(a, k=-1))            # the run's clockwise rotation
    x0, y0, x1, y1 = fj["crop_box"]; full = Image.open(seq / fj["frames"][0]["src_image"]).size[0]
    off = (full - y1, x0)                                               # crop origin in the rotated full image (x, y)
    valid = rot(np.array(Image.open(seq / "rgb_mask.png").convert("L")) > 127)
    vign = rot(np.array(Image.open(seq / "rgb_vignette.png").convert("RGB")).astype(np.float32) / 255.0)
    crop = (x1 - x0)
    small = static_masks(run, tag, n, dilate, crop)                     # crop-resolution static masks
    imgs, use = [], []
    for t in range(n):
        imgs.append(rot(np.array(Image.open(seq / fj["frames"][t]["src_image"]).convert("RGB"))))
        u = valid.copy(); u[off[1]:off[1] + crop, off[0]:off[0] + crop] &= small[t]
        use.append(u)
    # MPS semidense points (EgoLifter's filter), ADT world -> the run's world by the camera centres (Umeyama)
    tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    q = np.array([np.array(tf[fj["frames"][t]["src_image"]]["transform_matrix"])[:3, 3] for t in range(n)])
    p = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)[:, :3, 3]
    mq, mp = q.mean(0), p.mean(0)
    U, D, Vt = np.linalg.svd((p - mp).T @ (q - mq) / n)
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt
    sc = np.trace(np.diag(D) @ E) / ((q - mq) ** 2).sum(1).mean()
    res = np.linalg.norm(sc * (q - mq) @ R.T + mp - p, axis=1)
    pts = []
    with gzip.open(seq / "global_points.csv.gz", "rt") as fh:
        r = csv.reader(fh); h = next(r); ix = [h.index(k) for k in ("px_world", "py_world", "pz_world", "inv_dist_std", "dist_std")]
        for row in r:
            v = [float(row[i]) for i in ix]
            if v[3] < 0.001 and v[4] < 0.15:
                pts.append(v[:3])
    pts = sc * (np.array(pts) - mq) @ R.T + mp
    print(f"full frames {full} px, crop at {off}; ADT -> run world scale {sc:.4f}, centre residual {np.median(res):.4f} m; {len(pts)} semidense points", flush=True)
    return imgs, use, vign, off, crop, pts


def ssim(a, b):
    """SSIM map (3DGS's 11 x 11 Gaussian window) of two (3, H, W) images."""
    g = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None]).expand(3, 1, 11, 11)
    f = lambda x: F.conv2d(x[None], w, padding=5, groups=3)[0]
    mu_a, mu_b = f(a), f(b)
    va, vb, cov = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))


def depth_metrics(pred, gt, mask, scale=1.0):
    p, g = pred[mask] * scale, gt[mask]
    r = np.abs(p - g) / g
    return float(r.mean()), float((r < 0.05).mean()), float((r < 0.10).mean())


def main(args):
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    dev = "cuda"
    out_root = Path(args.output); run = out_root / args.name
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4).astype(np.float32)
    n = len(c2w)
    W = Image.open(run / "frames/000000.jpg").size[0]       # render at the frames' resolution
    deps, Ks504 = [], []
    for t in range(n):
        z = np.load(run / f"da3/results_output/frame_{t}.npz")
        deps.append(z["depth"].astype(np.float32)); Ks504.append(z["intrinsics"].astype(np.float32))
    Ks = np.stack(Ks504) * np.array([W / S, W / S, 1], np.float32)[:, None]
    vign = None; off = (0, 0); crop = W
    if args.full:
        imgs_np, use, vign, off, crop, semi = full_frames(run, n, args.dilate, args.tag)
        Ks = Ks + np.array([[0, 0, off[0]], [0, 0, off[1]], [0, 0, 0]], np.float32); W = imgs_np[0].shape[0]
    else:
        use = static_masks(run, args.tag, n, args.dilate, W)
    held = [t for t in range(n) if args.holdout and t % args.holdout == args.holdout // 2]
    train = [t for t in range(n) if t not in set(held)]
    print(f"{n} frames at {W} px ({len(train)} train, {len(held)} held out); static pixels {np.mean([u.mean() for u in use]):.3f}", flush=True)
    # initial Gaussians: --full: the MPS semidense points, grey (EgoLifter); else the depth on static pixels
    if args.full:
        pts, cols = semi, np.full((len(semi), 3), 0.5)
    else:
        pts, cols = [], []
        gv, gu = np.mgrid[2:S:4, 2:S:4]
        for t in train[::args.init_stride]:
            img = np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB").resize((S, S), Image.BILINEAR))
            m = use[t][(gv * W // S), (gu * W // S)] & (deps[t][gv, gu] > 0)
            pts.append(unproject(deps[t], Ks504[t], c2w[t])[gv, gu][m]); cols.append(img[gv, gu][m] / 255.0)
        pts, cols = np.concatenate(pts), np.concatenate(cols)
    keep = voxel_select(pts, args.voxel); pts, cols = pts[keep], cols[keep]
    print(f"{len(pts)} initial Gaussians", flush=True)
    centres = c2w[:, :3, 3]
    scene_scale = float(np.linalg.norm(centres - centres.mean(0), axis=1).max()) * 1.1
    N = len(pts)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(pts, dtype=torch.float32, device=dev)),
        "scales": torch.nn.Parameter(torch.full((N, 3), math.log(args.voxel), device=dev)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.full((N,), math.log(0.1 / 0.9), device=dev)),
        "sh0": torch.nn.Parameter(((torch.tensor(cols, dtype=torch.float32, device=dev) - 0.5) / C0_SH)[:, None]),
        "shN": torch.nn.Parameter(torch.zeros(N, 15, 3, device=dev)),
    })
    lr_pos = 1.6e-4 * scene_scale
    lrs = {"means": lr_pos, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    decay = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / args.iters))   # 1.6e-4 -> 1.6e-6
    strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=args.densify_until, reset_every=3000,
                               refine_every=100, grow_grad2d=2e-4, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)
    log_s = torch.zeros(n, device=dev, requires_grad=True)                   # per-frame depth scale
    opt_s = torch.optim.Adam([log_s], lr=1e-3)
    C = torch.tensor(c2w, device=dev); Kt = torch.tensor(Ks, device=dev)
    imgs = torch.tensor(np.stack(imgs_np) if args.full else np.stack([np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")) for t in range(n)]))  # uint8, CPU
    vig = torch.tensor(vign, device=dev) if vign is not None else None
    dep_t = torch.tensor(np.stack(deps), device=dev)
    masks = torch.tensor(np.stack(use))
    rng = np.random.default_rng(0)
    t0 = time.time()

    def render(t, sh_degree=3):
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        out, alpha, info = rasterization(params["means"], params["quats"] / params["quats"].norm(dim=1, keepdim=True),
                                         torch.exp(params["scales"]), torch.sigmoid(params["opacities"]), colors,
                                         torch.linalg.inv(C[t:t + 1]), Kt[t:t + 1], W, W, sh_degree=sh_degree,
                                         render_mode="RGB+ED", near_plane=0.05)
        return out[0], alpha[0, ..., 0], info

    for step in range(args.iters):
        t = train[int(rng.integers(len(train)))]
        out, alpha, info = render(t, min(3, step // 1000))
        strategy.step_pre_backward(params, optimizers, state, step, info)
        m = masks[t].to(dev)
        gt = imgs[t].to(dev).float() / 255.0
        rgb = out[..., :3].clamp(0, 1) * (vig if vig is not None else 1)      # EgoLifter: rendered x vignette
        l1 = (rgb - gt).abs()[m].mean()
        l_ssim = (1 - ssim(rgb.permute(2, 0, 1), gt.permute(2, 0, 1)).mean(0))[m].mean()
        D = torch.zeros(W, W, device=dev)
        D[off[1]:off[1] + crop, off[0]:off[0] + crop] = F.interpolate(dep_t[t][None, None], size=(crop, crop), mode="nearest")[0, 0]
        dm = m & (D > 0) & (alpha > 0.5)
        l_d = ((out[..., 3] - torch.exp(log_s[t]) * D).abs() / D.clamp(min=0.1))[dm].mean() if dm.any() else 0 * l1
        loss = (1 - args.dssim) * l1 + args.dssim * l_ssim + args.w_depth * l_d + 1e-2 * log_s.mean() ** 2
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=True)
        for o in optimizers.values():
            o.step(); o.zero_grad(set_to_none=True)
        decay.step(); opt_s.step(); opt_s.zero_grad(set_to_none=True)
        if (step + 1) % 1000 == 0:
            print(f"step {step + 1}/{args.iters}: l1 {l1.item():.4f} ssim {1 - l_ssim.item():.3f} depth {float(l_d):.4f} "
                  f"{len(params['means'])} Gaussians, {time.time() - t0:.0f}s", flush=True)
    # outputs + evaluation
    run_out = out_root / args.out
    (run_out / "da3/results_output").mkdir(parents=True, exist_ok=True)
    for f in ("valid_mask.png", "frames"):
        if not (run_out / f).exists():
            (run_out / f).symlink_to((run / f).resolve())
    psnr, psnr_crop = [], []
    with torch.no_grad():
        sh0 = params["sh0"][:, 0]
        np.savez_compressed(run_out / "da3/gaussians.npz", means=params["means"].cpu().numpy(),
                            quats=(params["quats"] / params["quats"].norm(dim=1, keepdim=True)).cpu().numpy(),
                            scales=torch.exp(params["scales"]).cpu().numpy(), opacity=torch.sigmoid(params["opacities"]).cpu().numpy(),
                            sh0=sh0.cpu().numpy(), shN=params["shN"].cpu().numpy(),
                            colors=(sh0 * C0_SH + 0.5).clamp(0, 1).cpu().numpy())
        np.savetxt(run_out / "da3/camera_poses.txt", c2w.reshape(n, 16))
        json.dump(json.load(open(run / "da3/chunks.json")), open(run_out / "da3/chunks.json", "w"))
        rend, inp, gts, msk = [], [], [], []
        grun = out_root / args.gt_run if args.gt_run else None
        for t in range(n):
            out, alpha, _ = render(t)
            if t in held:
                gt = imgs[t].to(dev).float() / 255.0; m = masks[t].to(dev)
                rgb = out[..., :3].clamp(0, 1) * (vig if vig is not None else 1)
                psnr.append(float(-10 * torch.log10(((rgb - gt) ** 2)[m].mean())))
                if args.full:                              # also on the crop only (comparable with crop-trained models)
                    sl = (slice(off[1], off[1] + crop), slice(off[0], off[0] + crop))
                    psnr_crop.append(float(-10 * torch.log10(((rgb[sl] - gt[sl]) ** 2)[m[sl]].mean())))
            Dc = torch.where(alpha > 0.5, out[..., 3], torch.zeros_like(alpha))[off[1]:off[1] + crop, off[0]:off[0] + crop]
            Dr = F.interpolate(Dc[None, None], size=(S, S), mode="nearest")[0, 0].cpu().numpy()
            img504 = np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB").resize((S, S), Image.BILINEAR))
            np.savez_compressed(run_out / f"da3/results_output/frame_{t}.npz", depth=Dr.astype(np.float32),
                                conf=(Dr > 0).astype(np.float32), intrinsics=Ks504[t], image=img504)
            if grun is not None and t % 5 == 0:
                G = np.load(grun / f"da3/results_output/frame_{t}.npz")["depth"]
                uc = use[t][off[1]:off[1] + crop, off[0]:off[0] + crop]
                u504 = uc[(np.arange(S) * crop // S)][:, (np.arange(S) * crop // S)]
                rend.append(Dr); inp.append(deps[t]); gts.append(G); msk.append(u504 & (G > 0) & (Dr > 0) & (deps[t] > 0))
    res = {"params": vars(args), "n_gaussians": len(params["means"]), "train_sec": time.time() - t0,
           "psnr_heldout_static": float(np.mean(psnr)) if psnr else None,
           "psnr_heldout_static_crop": float(np.mean(psnr_crop)) if psnr_crop else None,
           "depth_scales": torch.exp(log_s).detach().cpu().numpy().round(3).tolist()}
    if rend:
        R_, I_, G_, M_ = map(np.stack, (rend, inp, gts, msk))
        gs = lambda P: float(np.median(G_[M_] / P[M_]))
        res["depth"] = {name: dict(zip(["absrel", "within5", "within10"], depth_metrics(P, G_, M_))) | {"global_scale": gs(P)} |
                        dict(zip(["absrel_gs", "within5_gs", "within10_gs"], depth_metrics(P, G_, M_, gs(P))))
                        for name, P in (("rendered", R_), ("input_da3", I_))}
    json.dump(res, open(run_out / "da3/gs_eval.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("params", "depth_scales")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run (da3 depth + poses, frames, sam31/<tag>_final, ignore/people.npz)")
    ap.add_argument("--tag", default="lean5", help="linker tag: its moved_ids are left out")
    ap.add_argument("--out", required=True, help="output run name (under --output)")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--gt_run", default=None, help="run with GT depth for the depth evaluation (optional)")
    ap.add_argument("--dilate", type=int, default=6, help="dilation of the left-out masks (px at the frames' resolution)")
    ap.add_argument("--init_stride", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--densify_until", type=int, default=15000)
    ap.add_argument("--dssim", type=float, default=0.2)
    ap.add_argument("--w_depth", type=float, default=0.5)
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--full", type=int, default=1, help="EgoLifter's input: full 1408 px processed frames (vignette, valid mask), MPS semidense init")
    main(ap.parse_args())
