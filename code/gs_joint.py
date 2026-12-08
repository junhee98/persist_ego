"""The whole scene, static and dynamic, in one 3DGS: every Gaussian belongs to the static scene (owner 0) or to one
dynamic object (owner = its scene id); an object's Gaussians live in its own frame (gs_dyn.py's canonical model and
poses) and are placed by the frame's pose when rendered (outside the object's first..last sighting they are hidden;
between sightings it keeps the nearest sighting's pose). People and the wearer's body (scene video kinds person,
own_body), and dynamic objects without a gs_dyn.py model, are left out of every loss, so the scene is learnt without
them.
Training (gs_exp.py's recipe: 30k steps, densify 500-15k on all Gaussians, L1 + 0.2 SSIM, SH 3, DA3 depth loss with a
per-frame scale): RGB / depth over all pixels but people; the 16-d instance feature by the per-frame contrastive loss
and one learnt prototype per scene id (static linker ids and dynamic objects alike) over the same pixels.
Outputs output/<run>/gs/<out>/: gaussians.npz (+ owner, protos), eval.json (PSNR without people, valid / test; ADT:
instance query mIoU as gs_exp.py), viewer/gs plys by kind (static, wearer objects, other people's objects; objects at
their pose in --show_frame), renders video (RGB | id colours | kinds) in the run's viewer/videos."""
import argparse, json, math, subprocess, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation

from export_viewer import unproject, voxel_select
from gs_lift import contrastive_loss
from gs_refine import ssim
from gs_compose import qmul

PERSIST_EGO = Path(__file__).resolve().parents[1]
FS = 256


def main(args):
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from eval_sam31 import load_gt_mask
    dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
    run = Path(args.output) / args.name; out = run / "gs" / args.out; (out / "viewer/gs").mkdir(parents=True, exist_ok=True)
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
    Wc, off, vign = W, (0, 0), None                         # crop size, its origin in the rendered frame (x, y)
    if args.full:                                           # EgoLifter's view: the processed full frame (rotated like the run's
        rot = lambda a: np.ascontiguousarray(np.rot90(a, k=-1))   #   frames), its valid mask, render x vignette; the
        x0, y0, x1, y1 = fj["crop_box"]; Wf = Image.open(seq / "rgb_mask.png").size[0]   #   scene video / depth exist in the crop only
        off = (Wf - y1, x0); Ks = Ks + np.array([[0, 0, off[0]], [0, 0, off[1]], [0, 0, 0]], np.float32); W = Wf
        vmask = rot(np.array(Image.open(seq / "rgb_mask.png").convert("L")) > 127)
        vign = rot(np.array(Image.open(seq / "rgb_vignette.png").convert("RGB")).astype(np.float32) / 255) if (seq / "rgb_vignette.png").exists() else None
    incrop = np.zeros((W, W), bool); incrop[off[1]:off[1] + Wc, off[0]:off[0] + Wc] = True
    sc = {int(k): v for k, v in json.load(open(run / f"scene/{args.scene}/scene.json"))["ids"].items()}
    body = np.array([i for i, v in sc.items() if v.get("kind") in ("person", "own_body")], np.int64)
    idx = {i: k for k, i in enumerate(sorted(sc))}
    objs = sorted(int(p.name) for p in (run / "gsdyn").iterdir() if (p / "object.npz").exists() and int(p.name) in sc)
    unmodelled = [i for i, v in sc.items() if v.get("kind") in ("wearer_object", "other_object", "moved_unseen") and i not in objs]
    body = np.concatenate([body, np.array(unmodelled, np.int64)])   # dynamic objects gs_dyn.py could not model (no still
                                                                    #   segment): left out like people, not a ghost
    def scene(t, R, crop=False):
        """Scene-video ids at R x R: of the crop (crop=True), else of the rendered frame (-1 outside the crop)."""
        a = Image.open(run / f"scene/{args.scene}/ids/{t:06d}.png")
        if crop or not args.full:
            return np.array(a.resize((R, R), Image.NEAREST)).astype(np.int64)
        cv = np.full((W, W), -1, np.int64); cv[off[1]:off[1] + Wc, off[0]:off[0] + Wc] = np.array(a.resize((Wc, Wc), Image.NEAREST))
        return cv if R == W else cv[np.ix_(np.arange(R) * W // R, np.arange(R) * W // R)]
    # static Gaussians: DA3 points of the static pixels (not objects, not people), coloured, --voxel cells
    pts, cols = [], []
    gv, gu = np.mgrid[2:S:4, 2:S:4]
    for t in train[::args.init_stride]:
        img = np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB").resize((S, S), Image.BILINEAR)); ids = scene(t, S, crop=True)
        m = (deps[t][gv, gu] > 0) & ~np.isin(ids[gv, gu], np.concatenate([body, objs]))
        pts.append(unproject(deps[t], K504[t], c2w[t])[gv, gu][m]); cols.append(img[gv, gu][m] / 255.0)
    pts, cols = np.concatenate(pts).astype(np.float32), np.concatenate(cols).astype(np.float32)
    k = voxel_select(pts, args.voxel); pts, cols = pts[k], cols[k]
    from scipy.spatial import cKDTree
    sc_st = np.log(np.clip(np.sqrt((cKDTree(pts).query(pts, 4)[0][:, 1:] ** 2).mean(1)), 1e-7, None))
    # object Gaussians: gs_dyn.py's canonical models (object frame)
    M, Q, Sl, O, C, own = [pts], [np.tile([1.0, 0, 0, 0], (len(pts), 1))], [np.repeat(sc_st[:, None], 3, 1)], [np.full(len(pts), -2.2)], [cols], [np.zeros(len(pts))]
    span, pose_of = {}, {}
    for i in objs:
        z = np.load(run / f"gsdyn/{i}/object.npz"); M.append(z["means"]); Q.append(z["quats"]); Sl.append(np.log(z["scales"]))
        O.append(np.log(np.clip(z["opacity"], 1e-4, 1 - 1e-4) / (1 - np.clip(z["opacity"], 1e-4, 1 - 1e-4)))); C.append(np.clip(z["sh0"] * 0.28209479177387814 + 0.5, 0, 1))
        own.append(np.full(len(z["means"]), i)); fr = z["frames"]; span[i] = (fr[0], fr[-1])
        P = np.stack([z["poses"][int(np.argmin(np.abs(fr - t)))] for t in range(n)])
        pose_of[i] = (torch.tensor(P[:, :3, :3], dtype=torch.float32, device=dev), torch.tensor(P[:, :3, 3], dtype=torch.float32, device=dev),
                      torch.tensor(Rotation.from_matrix(P[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]], dtype=torch.float32, device=dev))
    cat = lambda L: torch.tensor(np.concatenate(L), dtype=torch.float32, device=dev)
    N = sum(len(m) for m in M)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(cat(M)), "quats": torch.nn.Parameter(cat(Q)), "scales": torch.nn.Parameter(cat(Sl)),
        "opacities": torch.nn.Parameter(cat(O)), "sh0": torch.nn.Parameter(((cat(C) - 0.5) / 0.28209479177387814)[:, None]),
        "shN": torch.nn.Parameter(torch.zeros(N, 15, 3, device=dev)), "feat": torch.nn.Parameter(torch.randn(N, args.dim, device=dev) * 0.1),
        "owner": torch.nn.Parameter(cat(own), requires_grad=False)})
    scene_scale = float(np.linalg.norm(c2w[:, :3, 3] - c2w[:, :3, 3].mean(0), axis=1).max()) * 1.1
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20, "feat": 2.5e-3, "owner": 0.0}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params if k != "owner"}
    decay = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / args.iters))
    protos = torch.nn.Parameter(torch.randn(len(idx), args.dim, device=dev) * 0.1); log_s = torch.zeros(n, device=dev, requires_grad=True)
    extra = [torch.optim.Adam([protos], lr=1e-2), torch.optim.Adam([log_s], lr=1e-3)]
    strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=15000, reset_every=3000, refine_every=100, grow_grad2d=2e-4, verbose=False)
    strategy.check_sanity(params, opts); state = strategy.initialize_state(scene_scale=scene_scale)
    Ct = torch.tensor(c2w, device=dev); Kt = torch.tensor(Ks, device=dev); Kf = Kt.clone(); Kf[:, :2] *= FS / W
    vm = torch.tensor(vmask, device=dev); vg = torch.tensor(vign, device=dev) if vign is not None else 1.0; inc = torch.tensor(incrop, device=dev)
    print(f"{n} frames; {len(pts)} static + {N - len(pts)} object Gaussians ({len(objs)} objects); {len(idx)} ids", flush=True)

    def placed(t, hide=()):
        """World means / quats and opacities at frame t (objects by their pose; hidden outside their span)."""
        m, q, o = params["means"], params["quats"] / params["quats"].norm(dim=1, keepdim=True), torch.sigmoid(params["opacities"])
        ow = params["owner"].round().long(); mw, qw, vis = m.clone(), q.clone(), torch.ones_like(o)
        for i in objs:
            sel = ow == i
            if not sel.any():
                continue
            R, tr, qq = pose_of[i]
            mw[sel] = m[sel] @ R[t].T + tr[t]; qw[sel] = qmul(qq[t][None], q[sel])
            if not (span[i][0] <= t <= span[i][1]) or i in args.hide:
                vis[sel] = 0
        for k in hide:
            vis[ow == k] = 0
        return mw, qw, o * vis

    def render(t, sh=3, feat=False, hide=()):
        mw, qw, o = placed(t, hide)
        common = dict(means=mw, quats=qw, scales=torch.exp(params["scales"]), opacities=o, viewmats=torch.linalg.inv(Ct[t:t + 1]), near_plane=0.05)
        if feat:
            return rasterization(colors=params["feat"], Ks=Kf[t:t + 1], width=FS, height=FS, **common)[0][0]
        o_, a, info = rasterization(colors=torch.cat([params["sh0"], params["shN"]], 1), Ks=Kt[t:t + 1], width=W, height=W, sh_degree=sh, render_mode="RGB+ED", **common)
        return o_[0], a[0, ..., 0], info

    imgs = {}
    def image(t):
        if t not in imgs:
            im = np.array(Image.open((seq / fj["frames"][t]["src_image"]) if args.full else (run / f"frames/{t:06d}.jpg")).convert("RGB"))
            imgs[t] = torch.from_numpy(np.ascontiguousarray(np.rot90(im, k=-1)) if args.full else im)
            if len(imgs) > 200:
                imgs.pop(next(iter(imgs)))
        return imgs[t].to(dev).float() / 255.0
    t0 = time.time()
    for step in range(args.iters):
        t = int(train[rng.integers(len(train))])
        rgb, alpha, info = render(t, min(3, step // 1000))
        strategy.step_pre_backward(params, opts, state, step, info)
        g = image(t); r3 = rgb[..., :3].clamp(0, 1) * vg; ids_w = scene(t, W)
        use = vm & ~torch.tensor(np.isin(ids_w, body), device=dev)
        l = 0.8 * (r3 - g).abs().mean(-1) + 0.2 * (1 - ssim(r3.permute(2, 0, 1), g.permute(2, 0, 1)).mean(0))
        loss = l[use].mean()
        D = torch.zeros(W, W, device=dev); D[off[1]:off[1] + Wc, off[0]:off[0] + Wc] = torch.tensor(np.array(Image.fromarray(deps[t]).resize((Wc, Wc), Image.NEAREST)), device=dev)
        dm = use & (D > 0) & (alpha > 0.5)
        if dm.any():
            loss = loss + args.w_depth * ((rgb[..., 3] - torch.exp(log_s[t]) * D).abs() / D.clamp(min=0.1))[dm].mean() + 1e-2 * log_s.mean() ** 2
        Fr = render(t, feat=True).reshape(-1, args.dim); ids_f = torch.tensor(scene(t, FS), device=dev).reshape(-1)
        uf = (F.interpolate(use[None, None].float(), size=(FS, FS))[0, 0].reshape(-1) > 0.5) & (ids_f > 0)
        pix = torch.nonzero(uf).squeeze(1); pix = pix[torch.randperm(len(pix), device=dev)[:args.n_samples]]
        l_c = l_id = torch.zeros((), device=dev)
        if len(pix) >= 8:
            lab = ids_f[pix]; l_c = contrastive_loss(Fr[pix], lab)
            l_id = F.cross_entropy(-(Fr[pix, None] - protos[None]).pow(2).sum(-1), torch.tensor([idx[int(i)] for i in lab.tolist()], device=dev))
            loss = loss + args.lambda_contr * l_c + args.lambda_id * l_id
        loss.backward()
        strategy.step_post_backward(params, opts, state, step, info, packed=True)
        for o in list(opts.values()) + extra:
            o.step(); o.zero_grad(set_to_none=True)
        decay.step()
        if (step + 1) % 1000 == 0:
            print(f"step {step + 1}: loss {float(loss):.4f} contr {float(l_c):.3f} id {float(l_id):.3f} | {len(params['means'])} G "
                  f"({int((params['owner'] > 0).sum())} on objects), {time.time() - t0:.0f}s", flush=True)
    res = {"params": vars(args), "n_gaussians": len(params["means"]), "object_gaussians": int((params["owner"] > 0).sum()), "train_sec": time.time() - t0}
    has_gt = (seq / "instances.json").exists()
    tfm = {x["image_path"]: x for x in json.load(open(seq / "transforms.json"))["frames"]}
    gt_dyn = set(json.load(open(seq / "transforms.json")).get("dynamic_instances_idx", []))
    def gt(t, R):
        g_ = load_gt_mask(seq, tfm[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 1); r = np.arange(R) * g_.shape[0] // R
        return g_[np.ix_(r, r)]
    with torch.no_grad():
        for name, sub in (("valid", valid), ("test", test)):
            ps, po, pf = [], [], []
            for t in sub[::max(1, len(sub) // args.eval_n)]:
                t = int(t); r3 = render(t)[0][..., :3].clamp(0, 1) * vg; g = image(t); ids_w = scene(t, W)
                use = vm & inc & ~torch.tensor(np.isin(ids_w, body), device=dev); ob = torch.tensor(np.isin(ids_w, objs), device=dev) & use
                e = (r3 - g) ** 2; ps.append(float(-10 * torch.log10(e[use].mean())))           # in the crop (people known)
                pf.append(float(-10 * torch.log10(e[vm].mean())))                             # the whole valid frame
                if ob.sum() > 100:
                    po.append(float(-10 * torch.log10(e[ob].mean())))
            res[name] = {"psnr_no_people": float(np.mean(ps)), "psnr_objects": float(np.mean(po)) if po else None, "psnr_full_valid": float(np.mean(pf))}
        if has_gt:                                          # instance query mIoU (gs_exp.py's protocol)
            inst = json.load(open(seq / "instances.json")); evf = [int(t) for t in np.concatenate([valid, test])[::2]]
            def crop_feat(t):                               # the feature map of the crop (GT exists there only)
                f = render(t, feat=True)
                if not args.full:
                    return f
                a0, a1 = off[1] * FS // W, (off[1] + Wc) * FS // W; b0, b1 = off[0] * FS // W, (off[0] + Wc) * FS // W
                return F.interpolate(f[a0:a1, b0:b1].permute(2, 0, 1)[None], size=(FS, FS), mode="bilinear")[0].permute(1, 2, 0)
            G = {int(t): gt(int(t), FS) for t in list(train[::4]) + evf}; Fe = {t: crop_feat(t) for t in G}
            vmf = np.array(Image.open(run / "valid_mask.png").convert("L").resize((FS, FS), Image.NEAREST)) >= 254
            objs_gt = [o for o in np.unique(np.concatenate([np.unique(G[t]) for t in evf])) if str(o) in inst and inst[str(o)].get("instance_name") not in (None, "ApartmentEnv")]
            thr = np.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8]); acc = {"static": [], "moving": []}
            for o in objs_gt:
                ev = [t for t in evf if (G[t] == o).sum() >= 0.002 * FS * FS]; ref = max((int(t) for t in train[::4]), key=lambda t: (G[t] == o).sum())
                if not ev or (G[ref] == o).sum() < 20:
                    continue
                q = Fe[ref][torch.tensor(G[ref] == o, device=dev)].mean(0); ious = []
                for t in ev:
                    d = (Fe[t] - q).pow(2).sum(-1).cpu().numpy(); gm = (G[t] == o) & vmf
                    ious.append([((d < h) & gm).sum() / max(1, ((d < h) | gm).sum()) for h in thr])
                acc["moving" if o in gt_dyn else "static"].append(np.mean(ious, 0))
            for k, v in acc.items():
                if v:
                    m = np.mean(v, 0); res[f"miou_{k}"] = {"best": float(m.max()), "thr": float(thr[m.argmax()]), "objects": len(v)}
        print(json.dumps({k: v for k, v in res.items() if k != "params"}), flush=True)
        json.dump(res, open(out / "eval.json", "w"), indent=1)
        g_ = {k: v.detach().cpu().numpy() for k, v in params.items()}
        np.savez_compressed(out / "gaussians.npz", **g_, protos=protos.detach().cpu().numpy())
        # Gaussian ids (nearest prototype), plys by kind at --show_frame, renders video
        Pt = protos.detach(); ids_sorted = sorted(idx)
        gid = np.concatenate([np.array(ids_sorted)[torch.cdist(params["feat"][a:a + 50000], Pt).argmin(1).cpu().numpy()] for a in range(0, len(params["feat"]), 50000)])
        ow = g_["owner"].round().astype(int); gid[ow > 0] = ow[ow > 0]
        np.save(out / "gaussian_ids.npy", gid)
        from egolifter_export import id_rgb, write_ply
        mw, qw, o = placed(args.show_frame if args.show_frame >= 0 else n - 1)
        xyz, rot, op = mw.cpu().numpy(), qw.cpu().numpy(), g_["opacities"]
        dc = g_["sh0"].reshape(-1, 3); rest = g_["shN"].transpose(0, 2, 1).reshape(-1, 45); scl = g_["scales"]
        kind = np.array([sc.get(int(i), {}).get("kind", "static") if j > 0 else "static" for i, j in zip(gid, ow)])
        keep = 1 / (1 + np.exp(-op)) >= 0.05; plys = []
        for nm, m in (("scene", keep), ("static", keep & (ow == 0)), ("wearer_objects", keep & (kind == "wearer_object")),
                      ("other_objects", keep & np.isin(kind, ["other_object", "moved_unseen"])),
                      ("ids", keep)):
            c_ = (id_rgb(gid) - 0.5) / 0.28209479177387814 if nm == "ids" else dc
            write_ply(out / f"viewer/gs/{nm}.ply", xyz[m], c_[m], (rest if nm != "ids" else np.zeros_like(rest))[m], op[m], scl[m], rot[m]); plys.append(f"{nm}.ply")
        fe = g_["feat"][keep]; fc = fe - fe.mean(0)                  # the instance feature as colour (3-d PCA, as EgoLifter's)
        _, _, Vt = np.linalg.svd(fc[np.random.default_rng(0).choice(len(fc), min(len(fc), 200000), replace=False)], full_matrices=False)
        pc_ = fc @ Vt[:3].T; pc_ = (pc_ - np.percentile(pc_, 2, 0)) / (np.percentile(pc_, 98, 0) - np.percentile(pc_, 2, 0) + 1e-9)
        write_ply(out / "viewer/gs/scene_feat.ply", xyz[keep], (pc_.clip(0, 1) - 0.5) / 0.28209479177387814, np.zeros_like(rest)[keep], op[keep], scl[keep], rot[keep]); plys.append("scene_feat.ply")
        cams = c2w[::30]
        up = -c2w[:, :3, 1].mean(0); up = up / np.linalg.norm(up)       # the cameras' mean up (OpenCV: -y)
        json.dump({"up": up.tolist(), "centre": c2w[:, :3, 3].mean(0).tolist(), "c2w": cams.reshape(-1, 16).round(5).tolist(), "frames": list(range(len(cams))),
                   "fov_y": float(2 * np.degrees(np.arctan(W / 2 / Ks[0, 1, 1]))), "plys": plys}, open(out / "viewer/gs/view.json", "w"))
        json.dump({"seq": f"{args.name}/gs/{args.out}", "splat_only": True}, open(out / "viewer/meta.json", "w"))
        vid = run / f"viewer/videos/joint_{args.out}.mp4"; R_ = 448
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{4 * R_}x{R_}", "-r", "10", "-i", "-",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(vid)], stdin=subprocess.PIPE)
        pal = (id_rgb(np.arange(1, 70000)) * 255).astype(np.uint8)
        other = [i for i in objs if sc[i]["kind"] != "wearer_object"]
        for t in range(0, n, 2):
            gt_ = np.array(Image.fromarray((image(t).cpu().numpy() * 255).astype(np.uint8)).resize((R_, R_)))
            rr = ((render(t)[0][..., :3].clamp(0, 1) * vg).cpu().numpy() * 255).astype(np.uint8)
            fe = render(t, feat=True).reshape(-1, args.dim); lab = np.array(ids_sorted)[torch.cdist(fe, Pt).argmin(1).cpu().numpy()].reshape(FS, FS)
            idv = pal[(lab - 1) % len(pal)]
            wo = ((render(t, hide=other)[0][..., :3].clamp(0, 1) * vg).cpu().numpy() * 255).astype(np.uint8)   # only the wearer's objects
            ff.stdin.write(np.hstack([gt_, np.array(Image.fromarray(rr).resize((R_, R_))), np.array(Image.fromarray(idv).resize((R_, R_), Image.NEAREST)),
                                      np.array(Image.fromarray(wo).resize((R_, R_)))]).tobytes())
        ff.stdin.close(); ff.wait(); print(f"-> {out}, {vid}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--out", default="joint")
    ap.add_argument("--scene", default="scene")
    ap.add_argument("--hide", type=int, nargs="*", default=[], help="object ids never shown (their Gaussians unused)")
    ap.add_argument("--full", action="store_true", help="train on the processed full frames (EgoLifter's view), not the run's crop")
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--init_stride", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--w_depth", type=float, default=0.5)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--n_samples", type=int, default=4096)
    ap.add_argument("--lambda_contr", type=float, default=0.1)
    ap.add_argument("--lambda_id", type=float, default=0.1)
    ap.add_argument("--eval_n", type=int, default=40)
    ap.add_argument("--show_frame", type=int, default=-1, help="frame whose object poses the plys show (-1: last)")
    main(ap.parse_args())
