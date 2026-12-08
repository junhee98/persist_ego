"""3DGS experiments on a run's frames (the crop, the run's poses): initial points x transient handling x instance learning.

Training follows EgoLifter's recipe (gs_refine.py / gs_lift.py: 30k steps, densify 500-15k, L1 + 0.2 SSIM, SH 3,
16-d instance feature (small random init: all-equal features are a saddle of the contrastive loss), contrastive loss of utils/contrastive.py). Split as EgoLifter: the first 80 % of the frames are
seen (every 5th held out = valid, the rest train), the last 20 % novel (every 2nd = test, none trained).
  --init      mps      MPS semidense points (EgoLifter's filter), grey, scale = mean distance to 3 nearest
              da3      the run's (MPS-aligned) DA3 depth of every --init_stride-th train frame, coloured, --voxel cells
              da3d     da3 + DA3 depth loss while training (per-frame scale, gs_refine.py)
  --transient none     every pixel
              ours     the scene video's non-static ids (merge_scene.py: objects, people, own body) left out
              unet     EgoLifter's transient U-Net (image -> transient prob m; GS loss x (1 - m); U-Net loss
                       (rgb - gt)^2 (1 - m) + 1e-2 |m|, lr 1e-5)
              unet_ours  the U-Net, also pulled to the scene video's non-static pixels (BCE, --w_sup)
  --inst      none / sam (EgoLifter: per-frame contrastive over its SAM masks, gsa_det_none_sam; ADT only)
              ids      per-frame contrastive over the scene video's ids + one learnt prototype per id across frames
                       (cross-entropy over -|f - P_k|^2, gs_lift.py)
              Contrastive / id losses use static pixels only (transient prob < .5, EgoLifter's 'thresh'), unless
              --inst_dyn: the non-static ids join the instance losses (their pixels still out of the RGB loss)
Evaluation (valid / test): PSNR on static pixels (ADT: GT not dynamic_instances_idx; else the scene video's static);
ADT: instance query mIoU (per GT object: query = mean rendered feature on its GT mask in the train frame where it is
biggest; predicted mask = pixels within a distance threshold, best threshold over a grid per run (oracle, as EgoLifter));
static and moving GT objects apart; transient IoU vs GT dynamic pixels. Writes output/<run>/gs/<out>/eval.json."""

import argparse
import gzip
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from export_viewer import unproject, voxel_select
from gs_lift import contrastive_loss
from gs_refine import ssim

PERSIST_EGO = Path(__file__).resolve().parents[1]
FS = 256                                                    # feature / mask resolution


class UNet(torch.nn.Module):
    """EgoLifter's transient net: ImageNet MobileNetV3-small-050 encoder, U-Net decoder, 224 px in, 1 channel out."""
    def __init__(self):
        super().__init__()
        import timm
        self.enc = timm.create_model("mobilenetv3_small_050", pretrained=True, features_only=True)
        ch = self.enc.feature_info.channels()
        self.up = torch.nn.ModuleList()
        c = ch[-1]
        for skip in ch[-2::-1]:
            self.up.append(torch.nn.Sequential(torch.nn.Conv2d(c + skip, skip, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(skip, skip, 3, padding=1), torch.nn.ReLU()))
            c = skip
        self.head = torch.nn.Conv2d(c, 1, 1)

    def forward(self, x):
        fs = self.enc((x - torch.tensor([0.485, 0.456, 0.406], device=x.device)[:, None, None]) / torch.tensor([0.229, 0.224, 0.225], device=x.device)[:, None, None])
        h = fs[-1]
        for blk, skip in zip(self.up, fs[-2::-1]):
            h = blk(torch.cat([F.interpolate(h, size=skip.shape[-2:], mode="bilinear"), skip], 1))
        return self.head(h)


def mps_points(run, fj, seq, c2w):
    """MPS semidense points (EgoLifter's filter) in the run's world (Umeyama on the camera centres)."""
    import pandas as pd
    f = seq / "global_points.csv.gz"
    if not f.exists():
        f = next((seq.parents[1] / "raw").glob(f"{fj['seq']}_M*/mps/slam/semidense_points.csv.gz"))
    pts = pd.read_csv(f, usecols=["px_world", "py_world", "pz_world", "inv_dist_std", "dist_std"])
    pts = pts[(pts.inv_dist_std < 0.001) & (pts.dist_std < 0.15)][["px_world", "py_world", "pz_world"]].to_numpy(np.float64)
    tf = {x["image_path"]: x for x in json.load(open(seq / "transforms.json"))["frames"]}
    q = np.array([np.array(tf[fr["src_image"]]["transform_matrix"])[:3, 3] for fr in fj["frames"]]); p = c2w[:, :3, 3].astype(np.float64)
    mq, mp = q.mean(0), p.mean(0); U, D, Vt = np.linalg.svd((p - mp).T @ (q - mq) / len(q))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt; sc = np.trace(np.diag(D) @ E) / ((q - mq) ** 2).sum(1).mean()
    print(f"MPS -> run world: scale {sc:.4f}, centre residual {np.median(np.linalg.norm(sc * (q - mq) @ R.T + mp - p, axis=1)):.4f}", flush=True)
    return (sc * (pts - mq) @ R.T + mp).astype(np.float32)


def main(args):
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from eval_sam31 import load_gt_mask
    dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
    run = Path(args.output) / args.name; out = run / "gs" / args.out; out.mkdir(parents=True, exist_ok=True)
    fj = json.load(open(run / "frames/frames.json")); seq = next((PERSIST_EGO / "dataset").glob(f"*/processed/{fj['seq']}"))
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4).astype(np.float32); n = len(c2w)
    seen, novel = np.arange(int(0.8 * n)), np.arange(int(0.8 * n), n)
    valid = seen[2::5]; train = np.setdiff1d(seen, valid); test = novel[::2]
    W = Image.open(run / "frames/000000.jpg").size[0]
    deps, K504 = [], []
    for t in range(n):
        z = np.load(run / f"da3/results_output/frame_{t}.npz"); deps.append(z["depth"].astype(np.float32)); K504.append(z["intrinsics"].astype(np.float32))
    S = deps[0].shape[0]; Ks = np.stack(K504) * np.array([W / S, W / S, 1], np.float32)[:, None]
    vmask = np.array(Image.open(run / "valid_mask.png").convert("L").resize((W, W), Image.NEAREST)) >= 254
    # the scene video (merge_scene.py): ids and non-static pixels, at FS and at W
    sc = json.load(open(run / f"scene/{args.scene}/scene.json"))["ids"]
    dyn_ids = np.array([int(i) for i, v in sc.items() if v.get("kind", "static") != "static"], np.int64)
    idx = {int(i): k for k, i in enumerate(sorted(int(i) for i in sc))}      # id -> prototype index
    body_ids = [int(i) for i, v in sc.items() if v.get("kind") in ("person", "own_body")]
    obj_ids = [int(i) for i, v in sc.items() if v.get("kind") in ("wearer_object", "other_object", "moved_unseen")]
    def scene(t, R):
        a = np.array(Image.open(run / f"scene/{args.scene}/ids/{t:06d}.png").resize((R, R), Image.NEAREST)).astype(np.int64)
        return a, np.isin(a, dyn_ids)
    has_gt = (seq / "instances.json").exists() and "dynamic_instances_idx" in json.load(open(seq / "transforms.json"))
    tfm = {x["image_path"]: x for x in json.load(open(seq / "transforms.json"))["frames"]}
    gt_dyn = set(json.load(open(seq / "transforms.json")).get("dynamic_instances_idx", [])) if has_gt else set()
    def gt(t, R):                                           # GT ids (uint64 uids), nearest-resized to R x R
        g_ = load_gt_mask(seq, tfm[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 1); r = np.arange(R) * g_.shape[0] // R
        return g_[np.ix_(r, r)]
    def gsa(t):                                             # EgoLifter's SAM masks (upright, full frame, 512) -> crop
        det = pickle.load(gzip.open(seq / "gsa_det_none_sam/images" / f"{Path(fj['frames'][t]['src_image']).stem}.pkl.gz"))
        m = np.full((512, 512), -1, np.int16)
        for k, mk in enumerate(det["mask"]):
            m[mk] = k
        raw = np.rot90(m, 1); x0, y0, x1, y1 = (np.array(fj["crop_box"]) * 512 / 1408).astype(int)
        c = np.ascontiguousarray(np.rot90(raw[y0:y1, x0:x1], k=-1))
        return np.array(Image.fromarray(c).resize((FS, FS), Image.NEAREST))
    print(f"{n} frames at {W} px: {len(train)} train, {len(valid)} valid, {len(test)} test; {len(dyn_ids)} non-static ids; GT {has_gt}", flush=True)
    # initial Gaussians
    if args.init == "mps":
        pts = mps_points(run, fj, seq, c2w); cols = np.full((len(pts), 3), 0.5, np.float32)
    else:
        pts, cols = [], []
        gv, gu = np.mgrid[2:S:4, 2:S:4]
        for t in train[::args.init_stride]:
            img = np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB").resize((S, S), Image.BILINEAR))
            _, dm = scene(t, S); m = (deps[t][gv, gu] > 0) & vmask[gv * W // S, gu * W // S] & (~dm[gv, gu] if args.transient != "none" else True)
            pts.append(unproject(deps[t], K504[t], c2w[t])[gv, gu][m]); cols.append(img[gv, gu][m] / 255.0)
        pts, cols = np.concatenate(pts).astype(np.float32), np.concatenate(cols).astype(np.float32)
        k = voxel_select(pts, args.voxel); pts, cols = pts[k], cols[k]
    from scipy.spatial import cKDTree
    d3 = cKDTree(pts).query(pts, 4)[0][:, 1:]; N = len(pts)
    scene_scale = float(np.linalg.norm(c2w[:, :3, 3] - c2w[:, :3, 3].mean(0), axis=1).max()) * 1.1
    print(f"init {args.init}: {N} Gaussians", flush=True)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(pts, device=dev)),
        "scales": torch.nn.Parameter(torch.tensor(np.log(np.clip(np.sqrt((d3 ** 2).mean(1)), 1e-7, None)), dtype=torch.float32, device=dev)[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.full((N,), math.log(0.1 / 0.9), device=dev)),
        "sh0": torch.nn.Parameter(((torch.tensor(cols, device=dev) - 0.5) / 0.28209479177387814)[:, None]),
        "shN": torch.nn.Parameter(torch.zeros(N, 15, 3, device=dev)),
    })
    if args.inst != "none":
        params["feat"] = torch.nn.Parameter(torch.randn(N, args.dim, device=dev) * 0.1)   # not zeros: a saddle of the contrastive loss
    if args.eval_npz:                                       # evaluate one of our trained models (gs_exp.py / gs_joint.py static part)
        z = np.load(args.eval_npz); keep = z["owner"] == 0 if "owner" in z.files else np.ones(len(z["means"]), bool)
        params = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.tensor(z[k][keep], device=dev)) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")})
        if args.inst != "none":
            params["feat"] = torch.nn.Parameter(torch.tensor(z["feat"][keep], device=dev))
        args.iters = 0
    if args.eval_ply:                                       # evaluate a trained EgoLifter model (its point_cloud.ply, ADT world)
        from plyfile import PlyData
        v = PlyData.read(args.eval_ply)["vertex"]; col = lambda pre: np.stack([v[f"{pre}{i}"] for i in range(sum(1 for q_ in v.properties if q_.name.startswith(pre)))], 1).astype(np.float32)
        N = len(v["x"]); rest = col("f_rest_")
        params = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.tensor(a, device=dev)) for k, a in (
            ("means", np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)), ("scales", col("scale_")), ("quats", col("rot_")),
            ("opacities", np.asarray(v["opacity"], np.float32)), ("sh0", col("f_dc_")[:, None]), ("shN", rest.reshape(N, 3, -1).transpose(0, 2, 1).copy()),
            ("feat", col("f_extra_")))})
        args.iters = 0
        # cameras into EgoLifter's (ADT) world: run world = A(ADT world), A rigid from the camera centres
        tf_ = {x["image_path"]: x for x in json.load(open(seq / "transforms.json"))["frames"]}
        q = np.array([np.array(tf_[fr["src_image"]]["transform_matrix"])[:3, 3] for fr in fj["frames"]]); p_ = c2w[:, :3, 3].astype(np.float64)
        mq, mp = q.mean(0), p_.mean(0); U, D_, Vt = np.linalg.svd((p_ - mp).T @ (q - mq) / len(q))
        E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt; sc_ = np.trace(np.diag(D_) @ E) / ((q - mq) ** 2).sum(1).mean()
        A = np.eye(4); A[:3, :3] = sc_ * R; A[:3, 3] = mp - sc_ * R @ mq
        print(f"EgoLifter model {N} Gaussians; run <- ADT scale {sc_:.4f}", flush=True)
        c2w = (np.linalg.inv(A) @ c2w).astype(np.float32)
        x0, y0, x1, y1 = fj["crop_box"]; vg = (np.array(Image.open(seq / "rgb_vignette.png").convert("RGB")).astype(np.float32) / 255.0 if (seq / "rgb_vignette.png").exists()
              else np.ones((1408, 1408, 3), np.float32))    # no vignette file (AEA / Ego-Exo4D inputs: all ones)
        vig_t = torch.tensor(np.ascontiguousarray(np.rot90(vg[y0:y1, x0:x1], k=-1)), device=dev)   # the run's crop and rotation
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20, "feat": 2.5e-3}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    decay = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / max(1, args.iters)))
    extra = []
    protos = torch.nn.Parameter(torch.randn(len(idx), args.dim, device=dev) * 0.1); extra.append(torch.optim.Adam([protos], lr=1e-2))
    log_s = torch.zeros(n, device=dev, requires_grad=True); extra.append(torch.optim.Adam([log_s], lr=1e-3))
    unet = None
    if args.transient.startswith("unet"):
        unet = UNet().to(dev); extra.append(torch.optim.Adam(unet.parameters(), lr=args.unet_lr))
    strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=15000, reset_every=3000, refine_every=100, grow_grad2d=2e-4, verbose=False)
    strategy.check_sanity(params, opts); state = strategy.initialize_state(scene_scale=scene_scale)
    C = torch.tensor(c2w, device=dev); Kt = torch.tensor(Ks, device=dev); Kf = Kt.clone(); Kf[:, :2] *= FS / W
    vm = torch.tensor(vmask, device=dev); vmf = F.interpolate(vm[None, None].float(), size=(FS, FS))[0, 0] > 0.5


    def render(t, sh=3, feat=False):
        common = dict(means=params["means"], quats=params["quats"] / params["quats"].norm(dim=1, keepdim=True), scales=torch.exp(params["scales"]),
                      opacities=torch.sigmoid(params["opacities"]), viewmats=torch.linalg.inv(C[t:t + 1]), near_plane=0.05)
        if feat:
            return rasterization(colors=params["feat"], Ks=Kf[t:t + 1], width=FS, height=FS, **common)[0][0]
        o, a, info = rasterization(colors=torch.cat([params["sh0"], params["shN"]], 1), Ks=Kt[t:t + 1], width=W, height=W, sh_degree=sh, render_mode="RGB+ED", **common)
        if args.eval_ply:                                   # EgoLifter: white background, render x vignette (its colours
            o = torch.cat([(o[..., :3] + (1 - a)) * vig_t, o[..., 3:]], -1)   #   are before the lens vignette)
        return o[0], a[0, ..., 0], info

    def transient(img):                                     # U-Net's transient prob at W
        x = F.interpolate(img.permute(2, 0, 1)[None], size=(224, 224), mode="bilinear")
        return torch.sigmoid(F.interpolate(unet(x), size=(W, W), mode="bilinear"))[0, 0]

    imgs = {}
    def image(t):
        if t not in imgs:
            imgs[t] = torch.from_numpy(np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")))
        return imgs[t].to(dev).float() / 255.0
    t0 = time.time(); logs = []
    for step in range(args.iters):
        t = int(train[rng.integers(len(train))])
        rgb, alpha, info = render(t, min(3, step // 1000))
        strategy.step_pre_backward(params, opts, state, step, info)
        g = image(t); rgb3 = rgb[..., :3].clamp(0, 1)
        pm = 0.8 * (rgb3 - g).abs().mean(-1) + 0.2 * (1 - ssim(rgb3.permute(2, 0, 1), g.permute(2, 0, 1)).mean(0))
        ids_w, dyn_w = scene(t, W); dyn_t = torch.tensor(ndimage.binary_dilation(dyn_w, iterations=args.dilate), device=dev)
        loss = 0 * pm.sum(); static = vm.clone()
        if args.transient == "ours":
            static &= ~dyn_t
        if unet is not None:
            m = transient(g)
            loss = loss + ((rgb3.detach() - g) ** 2).mean(-1)[vm].mul(1 - m[vm]).mean() + 1e-2 * m[vm].mean()
            if args.transient == "unet_ours":
                loss = loss + args.w_sup * F.binary_cross_entropy(m[vm].clamp(1e-4, 1 - 1e-4), dyn_t[vm].float())
            w = (1 - m).detach()
            static &= m.detach() < 0.5
            loss = loss + (pm * w)[vm].mean()
        else:
            loss = loss + pm[static].mean()
        if args.init == "da3d":
            D = torch.tensor(np.array(Image.fromarray(deps[t]).resize((W, W), Image.NEAREST)), device=dev)
            dm = static & (D > 0) & (alpha > 0.5)
            if dm.any():
                loss = loss + args.w_depth * ((rgb[..., 3] - torch.exp(log_s[t]) * D).abs() / D.clamp(min=0.1))[dm].mean() + 1e-2 * log_s.mean() ** 2
        l_c = l_id = torch.zeros((), device=dev)
        if args.inst != "none":
            Fr = render(t, feat=True).reshape(-1, args.dim)
            st = F.interpolate(static[None, None].float(), size=(FS, FS))[0, 0].reshape(-1) > 0.5
            ids_f, dyn_f = scene(t, FS); ids_f = torch.tensor(ids_f, device=dev).reshape(-1)
            use = (st | (vmf.reshape(-1) & torch.tensor(dyn_f, device=dev).reshape(-1))) if args.inst_dyn else st
            lab = torch.tensor(gsa(t), device=dev).reshape(-1).long() if args.inst == "sam" else ids_f.where(ids_f > 0, torch.full_like(ids_f, -1))
            pix = torch.nonzero(use & (lab >= 0)).squeeze(1); pix = pix[torch.randperm(len(pix), device=dev)[:args.n_samples]]
            if len(pix) >= 8:
                l_c = contrastive_loss(Fr[pix], lab[pix])
                if args.inst == "ids":
                    li = torch.tensor([idx[int(i)] for i in lab[pix].tolist()], device=dev)
                    l_id = F.cross_entropy(-(Fr[pix, None] - protos[None]).pow(2).sum(-1), li)
            loss = loss + args.lambda_contr * l_c + args.lambda_id * l_id
        loss.backward()
        strategy.step_post_backward(params, opts, state, step, info, packed=True)
        for o in list(opts.values()) + extra:
            o.step(); o.zero_grad(set_to_none=True)
        decay.step()
        if (step + 1) % 1000 == 0:
            logs.append(dict(step=step + 1, loss=float(loss), contr=float(l_c), id=float(l_id), n=len(params["means"]), sec=time.time() - t0))
            print(f"step {step + 1}: loss {float(loss):.4f} contr {float(l_c):.3f} id {float(l_id):.3f} | {len(params['means'])} G, {time.time() - t0:.0f}s", flush=True)
    res = {"params": vars(args), "logs": logs, "n_gaussians": len(params["means"]), "train_sec": time.time() - t0}
    with torch.no_grad():
        # PSNR on static pixels; transient IoU vs GT dynamic
        for name, sub in (("valid", valid), ("test", test)):
            ps, tri, pn, po = [], [], [], []
            for t in sub[::max(1, len(sub) // args.eval_n)]:
                t = int(t); rgb = render(t)[0][..., :3].clamp(0, 1); g = image(t)
                ids_w = scene(t, W)[0]; e = (rgb - g) ** 2          # gs_joint.py's measures: all but people / own body, objects
                use = vm & ~torch.tensor(np.isin(ids_w, body_ids), device=dev); ob = use & torch.tensor(np.isin(ids_w, obj_ids), device=dev)
                pn.append(float(-10 * torch.log10(e[use].mean())))
                if ob.sum() > 100:
                    po.append(float(-10 * torch.log10(e[ob].mean())))
                if has_gt:
                    gd = np.isin(gt(t, W), list(gt_dyn))
                else:
                    gd = scene(t, W)[1]
                st = vm & ~torch.tensor(ndimage.binary_dilation(gd, iterations=args.dilate), device=dev)
                ps.append(float(-10 * torch.log10(((rgb - g) ** 2)[st].mean())))
                if unet is not None and has_gt:
                    p = (transient(g) > 0.5).cpu().numpy() & vmask; tri.append(((p & gd).sum(), (p | gd).sum()))
            res[name] = {"static_psnr": float(np.mean(ps)), "frames": len(ps), "psnr_no_people": float(np.mean(pn)), "psnr_objects": float(np.mean(po)) if po else None}
            if tri:
                res[name]["transient_iou_gt"] = float(sum(a for a, _ in tri) / max(1, sum(b for _, b in tri)))
        # instance query mIoU (ADT)
        if args.inst != "none" and has_gt:
            inst = json.load(open(seq / "instances.json")); evf = [int(t) for t in np.concatenate([valid, test])[::2]]
            G = {int(t): gt(int(t), FS) for t in list(train[::4]) + evf}
            Fe = {t: render(int(t), feat=True) for t in G}
            area = lambda o, t: (G[t] == o).sum()
            objs = [o for o in np.unique(np.concatenate([np.unique(G[t]) for t in evf])) if str(o) in inst and inst[str(o)].get("instance_name") not in (None, "ApartmentEnv")]
            vmf_np = vmf.cpu().numpy(); thr = np.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8]); acc = {"static": [], "moving": []}
            for o in objs:
                ev = [t for t in evf if area(o, t) >= 0.002 * FS * FS]
                ref = max((int(t) for t in train[::4]), key=lambda t: area(o, t))
                if not ev or area(o, ref) < 20:
                    continue
                q = Fe[ref][torch.tensor(G[ref] == o, device=dev)].mean(0)
                ious = []
                for t in ev:
                    d = (Fe[t] - q).pow(2).sum(-1).cpu().numpy(); gm = (G[t] == o) & vmf_np
                    ious.append([((d < h) & gm).sum() / max(1, ((d < h) | gm).sum()) for h in thr])
                acc["moving" if o in gt_dyn else "static"].append(np.mean(ious, 0))
            for k, v in acc.items():
                if v:
                    m = np.mean(v, 0); res[f"miou_{k}"] = {"best": float(m.max()), "thr": float(thr[m.argmax()]), "objects": len(v)}
    print(json.dumps({k: v for k, v in res.items() if k not in ("params", "logs")}), flush=True)
    json.dump(res, open(out / "eval.json", "w"), indent=1)
    np.savez_compressed(out / "gaussians.npz", **{k: v.detach().cpu().numpy() for k, v in params.items()}, protos=protos.detach().cpu().numpy())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", default="scene", help="merge_scene.py tag")
    ap.add_argument("--init", choices=["mps", "da3", "da3d"], default="mps")
    ap.add_argument("--transient", choices=["none", "ours", "unet", "unet_ours"], default="ours")
    ap.add_argument("--inst", choices=["none", "sam", "ids"], default="none")
    ap.add_argument("--inst_dyn", action="store_true")
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--init_stride", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--w_depth", type=float, default=0.5)
    ap.add_argument("--dilate", type=int, default=6)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--n_samples", type=int, default=4096)
    ap.add_argument("--lambda_contr", type=float, default=0.1)
    ap.add_argument("--lambda_id", type=float, default=0.1)
    ap.add_argument("--unet_lr", type=float, default=1e-5)
    ap.add_argument("--w_sup", type=float, default=0.1)
    ap.add_argument("--eval_n", type=int, default=40)
    ap.add_argument("--eval_npz", default=None, help="only evaluate this gaussians.npz (ours) on the run's frames")
    ap.add_argument("--eval_ply", default=None, help="only evaluate this EgoLifter point_cloud.ply (ADT world) on the run's frames")
    main(ap.parse_args())
