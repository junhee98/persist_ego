"""3DGS of the whole sequence with an instance feature per Gaussian (EgoLifter's lifting), reinforced by our ids.

Input and settings follow EgoLifter on ADT (third_party/egolifter, scene/dataset_readers/aria.py): every processed RGB
frame (stride 1), raw orientation, transforms.json poses, valid-pixel mask and vignette, MPS semidense init (its
filter), split: the first 80 % seen (every 5th valid, the rest train), the last 20 % novel (every 2nd valid_novel,
the rest test). RGB: gs_refine.py's recipe (EgoLifter vanilla30k: L1 + 0.2 SSIM of render x vignette on valid pixels,
30k steps, densify 500-15k) on ALL pixels: nothing is left out while training.
Instance feature (16-d, zero init, lr 2.5e-3, gradients into the geometry too, as EgoLifter):
  contrastive  EgoLifter's loss (utils/contrastive.py: Euclidean kernel, temperature 1 / 100, sum in log, 4096 pixels)
               within each frame over its SAM masks (gsa_det_none_sam, EgoLifter's 2D input), x --lambda_contr
  id           ours: the linker's ids persist across frames, so pixels of one id in any frame are pulled to one learnt
               prototype per id and pushed from the others (cross-entropy over -|f - P_k|^2, the same kernel), on the
               frames with ids (--run's frames, stride 3); people / hands are one more class, x --lambda_id
Afterwards each Gaussian takes its nearest prototype (softmax probability >= --assign); the static scene is the Gaussians
not assigned to an id the linker saw move (--run's moved_ids) or to people.
Writes output/<out>/viewer/gs/: scene.ply, scene_static.ply, scene_dynamic.ply, scene_id.ply, scene_feat.ply, ids.npy,
view.json, and output/<out>/eval.json (PSNR on valid / test, all valid pixels and GT-static pixels)."""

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

from egolifter_export import id_rgb, write_ply
from gs_refine import ssim

PERSIST_EGO = Path(__file__).resolve().parents[1]
C0 = 0.28209479177387814
FS = 512                                                   # feature / mask resolution (GSA masks are 512 px)


def contrastive_loss(f, lab, temperature=100.0):
    """EgoLifter's contrastive_loss (integer labels, sum_in_log=True)."""
    sim = (lab[:, None] == lab[None]).float().fill_diagonal_(0)
    d2 = (f[:, None] - f[None]).pow(2).sum(-1)
    T = torch.where(sim == 1, torch.full_like(d2, temperature), torch.ones_like(d2))   # EgoLifter: positives T, negatives 1
    p = torch.exp(torch.exp(-d2 / T))
    prob = (p * sim).sum(-1) / p.sum(-1)
    return -prob[prob > 0].log().sum() / len(f)


class Frames(torch.utils.data.Dataset):
    """Image (raw orientation, uint8), EgoLifter's SAM label map and our id map (FS px, raw orientation; -1 none)."""
    def __init__(self, seq, names, ids):
        self.seq, self.names, self.ids = seq, names, ids

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img = torch.from_numpy(np.array(Image.open(self.seq / "images" / f"{self.names[i]}.jpg").convert("RGB")))
        det = pickle.load(gzip.open(self.seq / "gsa_det_none_sam/images" / f"{self.names[i]}.pkl.gz"))
        sam = np.full((FS, FS), -1, np.int16)
        for k, m in enumerate(det["mask"]):
            sam[m] = k
        sam = np.rot90(sam, 1).copy()                      # GSA results are upright (EgoLifter rotates them back)
        idm = self.ids.get(self.names[i])
        return i, img, torch.from_numpy(sam), torch.from_numpy(idm if idm is not None else np.zeros(0, np.int16))


def main(args):
    if not args.n_ids:                                     # ids 1.. largest id, then the people class
        args.n_ids = max(int(k) for k in json.load(open(Path(args.output) / args.run / f"sam31/{args.tag}/merged/tracks.json"))["instances"]) + 2
    if args.export_only:                                   # re-run the assignment / export of a trained model
        seq = PERSIST_EGO / "dataset/adt/processed" / args.seq; out = Path(args.output) / args.out
        tf = sorted([f for f in json.load(open(seq / "transforms.json"))["frames"] if f["camera_name"] == "rgb"], key=lambda f: f["image_path"])
        c2w = np.array([f["transform_matrix"] for f in tf], np.float32)
        K = np.array([[tf[0]["fx"], 0, tf[0]["cx"]], [0, tf[0]["fy"], tf[0]["cy"]], [0, 0, 1]], np.float32)
        z = np.load(out / "gaussians.npz"); g = {k: z[k] for k in z.files if k not in ("protos", "ids")}
        moved = set(json.load(open(Path(args.output) / args.run / f"sam31/{args.tag}/merged/tracks.json"))["moved_ids"])
        return export(out, g, z["protos"], moved, args, c2w, K, tf[0]["w"])
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
    seq = PERSIST_EGO / "dataset/adt/processed" / args.seq
    run = Path(args.output) / args.run; out = Path(args.output) / args.out; (out / "viewer/gs").mkdir(parents=True, exist_ok=True)
    tf = sorted([f for f in json.load(open(seq / "transforms.json"))["frames"] if f["camera_name"] == "rgb"], key=lambda f: f["image_path"])
    names = [Path(f["image_path"]).stem for f in tf]; n = len(tf)
    seen, novel = np.arange(int(0.8 * n)), np.arange(int(0.8 * n), n)
    valid = seen[::5]; train = np.setdiff1d(seen, valid); valid_novel = novel[::2]; test = np.setdiff1d(novel, valid_novel)
    c2w = np.array([f["transform_matrix"] for f in tf], np.float32)
    W = tf[0]["w"]; K = np.array([[tf[0]["fx"], 0, tf[0]["cx"]], [0, tf[0]["fy"], tf[0]["cy"]], [0, 0, 1]], np.float32)
    vmask = torch.tensor(np.array(Image.open(seq / "rgb_mask.png").convert("L")) / 255.0 > 0.5, device=dev)
    vign = torch.tensor(np.array(Image.open(seq / "rgb_vignette.png").convert("RGB")) / 255.0, dtype=torch.float32, device=dev)
    # our ids (upright, --run's frames) -> raw orientation, FS px; people -> class --n_ids - 1
    fj = json.load(open(run / "frames/frames.json")); people = np.unpackbits(np.load(run / "ignore/people.npz")["masks"], axis=-1)
    ids = {}
    for t, f in enumerate(fj["frames"]):
        m = np.array(Image.open(run / f"sam31/{args.tag}/merged/ids/{t:06d}.png").resize((FS, FS), Image.NEAREST)).astype(np.int16)
        assert m.max() < args.n_ids - 1, "raise --n_ids"
        m[m == 0] = -1
        pp = np.array(Image.fromarray(people[t, :, :people.shape[1]] * 255).resize((FS, FS), Image.NEAREST)) > 0
        m[pp] = args.n_ids - 1
        ids[Path(f["src_image"]).stem] = np.rot90(m, 1).copy()   # upright -> raw (Aria) orientation
    moved = set(json.load(open(run / f"sam31/{args.tag}/merged/tracks.json"))["moved_ids"])
    print(f"{n} frames ({len(train)} train, {len(valid)} valid, {len(test)} test), ids on {sum(names[i] in ids for i in train)} train frames, "
          f"{len(moved)} moved ids", flush=True)
    # MPS semidense init (EgoLifter's read_aria_ply filter), grey
    import pandas as pd
    pts = pd.read_csv(seq / "global_points.csv.gz", usecols=["px_world", "py_world", "pz_world", "inv_dist_std", "dist_std"])
    pts = pts[(pts.inv_dist_std < 0.001) & (pts.dist_std < 0.15)][["px_world", "py_world", "pz_world"]].to_numpy(np.float32)
    from scipy.spatial import cKDTree
    d3 = cKDTree(pts).query(pts, 4)[0][:, 1:]               # 3DGS: initial scale = mean distance to 3 nearest points
    N = len(pts); scene_scale = float(np.linalg.norm(c2w[:, :3, 3] - c2w[:, :3, 3].mean(0), axis=1).max()) * 1.1
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(pts, device=dev)),
        "scales": torch.nn.Parameter(torch.tensor(np.log(np.clip(np.sqrt((d3 ** 2).mean(1)), 1e-7, None)), dtype=torch.float32, device=dev)[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.full((N,), math.log(0.1 / 0.9), device=dev)),
        "sh0": torch.nn.Parameter(torch.zeros(N, 1, 3, device=dev)),          # grey (0.5)
        "shN": torch.nn.Parameter(torch.zeros(N, 15, 3, device=dev)),
        "feat": torch.nn.Parameter(torch.zeros(N, args.dim, device=dev)),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20, "feat": 2.5e-3}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    decay = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / args.iters))
    protos = torch.nn.Parameter(torch.randn(args.n_ids, args.dim, device=dev) * 0.1)   # one learnt point per id
    opt_p = torch.optim.Adam([protos], lr=1e-2)
    strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=15000, reset_every=3000, refine_every=100,
                               grow_grad2d=2e-4, verbose=False)
    strategy.check_sanity(params, opts); state = strategy.initialize_state(scene_scale=scene_scale)
    C = torch.tensor(c2w, device=dev); Kt = torch.tensor(K, device=dev); Kf = Kt.clone(); Kf[:2] *= FS / W

    def render(i, feat=False, sh=3):
        common = dict(means=params["means"], quats=params["quats"] / params["quats"].norm(dim=1, keepdim=True),
                      scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
                      viewmats=torch.linalg.inv(C[i:i + 1]), near_plane=0.05)
        if feat:
            o, _, _ = rasterization(colors=params["feat"], Ks=Kf[None], width=FS, height=FS, **common)
            return o[0]
        o, a, info = rasterization(colors=torch.cat([params["sh0"], params["shN"]], 1), Ks=Kt[None], width=W, height=W,
                                   sh_degree=sh, **common)
        return o[0], info

    loader = torch.utils.data.DataLoader(Frames(seq, names, ids), sampler=rng.choice(train, args.iters).tolist(),
                                         batch_size=None, num_workers=8, prefetch_factor=4)
    t0 = time.time(); logs = []
    for step, (j, img, sam, idm) in enumerate(loader):
        i = int(j)
        out_rgb, info = render(i, sh=min(3, step // 1000))
        strategy.step_pre_backward(params, opts, state, step, info)
        gt = img.to(dev).float() / 255.0
        rgb = out_rgb.clamp(0, 1) * vign
        l1 = (rgb - gt).abs()[vmask].mean()
        l_ssim = (1 - ssim(rgb.permute(2, 0, 1), gt.permute(2, 0, 1)).mean(0))[vmask].mean()
        loss = 0.8 * l1 + 0.2 * l_ssim
        Fr = render(i, feat=True).reshape(-1, args.dim)
        vs = F.interpolate(vmask[None, None].float(), size=(FS, FS))[0, 0].reshape(-1) > 0.5
        lab = sam.to(dev).reshape(-1).long()
        pix = torch.nonzero(vs & (lab >= 0)).squeeze(1)
        pix = pix[torch.randperm(len(pix), device=dev)[:args.n_samples]]
        l_c = contrastive_loss(Fr[pix], lab[pix]) if len(pix) >= 8 else 0 * l1
        loss = loss + args.lambda_contr * l_c
        l_id = 0 * l1
        if idm.numel():                                    # ours: one prototype per persistent id
            li = idm.to(dev).reshape(-1).long()
            pix = torch.nonzero(vs & (li >= 0)).squeeze(1)
            pix = pix[torch.randperm(len(pix), device=dev)[:args.n_samples]]
            if len(pix) >= 8:
                logit = -(Fr[pix, None] - protos[None]).pow(2).sum(-1)
                l_id = F.cross_entropy(logit, li[pix])
                loss = loss + args.lambda_id * l_id
        loss.backward()
        strategy.step_post_backward(params, opts, state, step, info, packed=True)
        for o in list(opts.values()) + [opt_p]:
            o.step(); o.zero_grad(set_to_none=True)
        decay.step()
        if (step + 1) % 500 == 0:
            logs.append(dict(step=step + 1, l1=float(l1), contr=float(l_c), id=float(l_id), n=len(params["means"])))
            print(f"step {step + 1}: l1 {float(l1):.4f} contr {float(l_c):.3f} id {float(l_id):.3f} | {len(params['means'])} Gaussians, "
                  f"{(time.time() - t0) / (step + 1):.3f} s/step", flush=True)
    # evaluation: PSNR on valid / test, all valid pixels and GT-static pixels (EgoLifter's static_psnr)
    dyn_ids = json.load(open(seq / "transforms.json"))["dynamic_instances_idx"]
    res = {"logs": logs, "params": vars(args)}
    with torch.no_grad():
        for name, sub in (("valid", valid), ("test", test)):
            ps, pst = [], []
            for i in sub[::max(1, len(sub) // args.eval_n)]:
                gt = torch.tensor(np.array(Image.open(seq / "images" / f"{names[i]}.jpg").convert("RGB")) / 255.0, dtype=torch.float32, device=dev)
                rgb = render(int(i))[0].clamp(0, 1) * vign
                seg = pickle.load(gzip.open(seq / tf[i]["segmentation_path"]))
                st = vmask & torch.tensor(~np.isin(seg, dyn_ids), device=dev)
                for m, acc in ((vmask, ps), (st, pst)):
                    acc.append(float(-10 * torch.log10(((rgb - gt) ** 2)[m].mean())))
            res[name] = {"psnr": float(np.mean(ps)), "static_psnr": float(np.mean(pst)), "frames": len(ps)}
        print(json.dumps({k: v for k, v in res.items() if k in ("valid", "test")}), flush=True)
    g = {k: v.detach().cpu().numpy() for k, v in params.items()}
    np.savez_compressed(out / "gaussians.npz", **g, protos=protos.detach().cpu().numpy())
    json.dump(res, open(out / "eval.json", "w"), indent=1)
    export(out, g, protos.detach().cpu().numpy(), moved, args, c2w, K, W)


def export(out, g, P, moved, args, c2w, K, W):
    """Each Gaussian takes the id of its nearest prototype when that prototype's softmax probability (over all
    prototypes, the id loss's own scores -|f - P_k|^2) is >= --assign; the static scene is the Gaussians not assigned
    to a moved id or to people. Writes the .ply files, ids.npy, view.json; adds the shares to eval.json."""
    f, Pt = torch.tensor(g["feat"], device="cuda"), torch.tensor(P, device="cuda")
    gid = np.zeros(len(f), np.int64)
    for a in range(0, len(f), 50000):
        pr = torch.softmax(-torch.cdist(f[a:a + 50000], Pt).pow(2), 1); v, k = pr.max(1)
        gid[a:a + 50000] = torch.where(v >= args.assign, k, torch.zeros_like(k)).cpu().numpy()
    op = g["opacities"]; keep = 1 / (1 + np.exp(-op)) >= 0.05
    xyz, sc = g["means"], g["scales"]; rot = g["quats"] / np.linalg.norm(g["quats"], axis=1, keepdims=True)
    dc = g["sh0"].reshape(-1, 3); rest = g["shN"].transpose(0, 2, 1).reshape(-1, 45)
    dynamic = np.isin(gid, list(moved)) | (gid == args.n_ids - 1)
    gs = out / "viewer/gs"; z = np.zeros_like(rest)
    np.save(gs / "ids.npy", gid[keep])
    for nm, m, c, r in (("scene", keep, dc, rest), ("scene_static", keep & ~dynamic, dc, rest), ("scene_dynamic", keep & dynamic, dc, rest),
                        ("scene_id", keep, (id_rgb(np.where(gid == args.n_ids - 1, 0, gid)) - 0.5) / C0, z)):
        write_ply(gs / f"{nm}.ply", xyz[m], c[m], r[m], op[m], sc[m], rot[m])
    fe = g["feat"][keep]; fc = fe - fe.mean(0)
    _, _, Vt = np.linalg.svd(fc[np.random.default_rng(0).choice(len(fc), min(len(fc), 200000), replace=False)], full_matrices=False)
    p = fc @ Vt[:3].T; p = (p - np.percentile(p, 2, 0)) / (np.percentile(p, 98, 0) - np.percentile(p, 2, 0) + 1e-9)
    write_ply(gs / "scene_feat.ply", xyz[keep], (p.clip(0, 1) - 0.5) / C0, z[keep], op[keep], sc[keep], rot[keep])
    cams = c2w[::30]
    json.dump({"up": [0, 1, 0], "centre": c2w[:, :3, 3].mean(0).tolist(), "c2w": cams.reshape(-1, 16).round(5).tolist(),
               "frames": list(range(len(cams))), "fov_y": float(2 * np.degrees(np.arctan(W / 2 / K[1, 1]))),
               "plys": ["scene.ply", "scene_static.ply", "scene_dynamic.ply", "scene_id.ply", "scene_feat.ply"]}, open(gs / "view.json", "w"))
    if not (out / "viewer/meta.json").exists():
        json.dump({"seq": args.out, "splat_only": True}, open(out / "viewer/meta.json", "w"))
    res = json.load(open(out / "eval.json"))
    res.update(n_gaussians=int(keep.sum()), assigned=float(np.mean(gid[keep] > 0)), dynamic=float(np.mean(dynamic[keep])),
               people=float(np.mean(gid[keep] == args.n_ids - 1)), distinct_ids=int(len(np.unique(gid[keep][gid[keep] > 0]))))
    json.dump(res, open(out / "eval.json", "w"), indent=1)
    print(f"{keep.sum()} Gaussians, {res['assigned']:.2f} assigned an id ({res['distinct_ids']} ids), {res['dynamic']:.3f} dynamic -> {gs}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="processed ADT sequence")
    ap.add_argument("--run", required=True, help="our run (ids: sam31/<tag>, moved_ids, ignore/people.npz)")
    ap.add_argument("--tag", default="lean7_final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--n_ids", type=int, default=0, help="> largest id; the last class is people (0: from the run's ids)")
    ap.add_argument("--n_samples", type=int, default=4096)
    ap.add_argument("--lambda_contr", type=float, default=0.1)
    ap.add_argument("--lambda_id", type=float, default=0.1, help="0 = EgoLifter's lifting only")
    ap.add_argument("--assign", type=float, default=0.5, help="softmax probability of the nearest prototype needed to take its id")
    ap.add_argument("--export_only", action="store_true", help="redo the assignment and export from output/<out>/gaussians.npz")
    ap.add_argument("--eval_n", type=int, default=60, help="frames per subset for the PSNR")
    main(ap.parse_args())
