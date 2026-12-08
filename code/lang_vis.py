"""Text queries on the joint 3DGS, for looking at: per query, every id's relevancy is SigLIP's own pair probability
sigmoid(scale * cos(text, id embedding) + bias) (lang_ids.py), shown relative to the most relevant id.
Video viewer/videos/lang_<model>.mp4: | RGB render | one panel per query (relevancy over the render, turbo) |, the
pixels' ids from the rendered instance feature (nearest prototype; dynamic objects at the frame's pose).
Viewer: gs/<model>/viewer/gs/query_<text>.ply per query (Gaussians coloured by their id's relevancy; objects at the
last frame) added to view.json.
usage: lang_vis.py --name <run> --queries cup "cutting board" knife [--model joint]"""
import argparse, json, subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from gs_compose import qmul

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    from gsplat import rasterization
    dev = "cuda"; run = Path(args.output) / args.name; mdir = run / "gs" / args.model
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4).astype(np.float32); n = len(c2w)
    W = args.size; K = np.load(run / "da3/results_output/frame_0.npz")["intrinsics"] * np.array([W / 504, W / 504, 1], np.float32)[:, None]
    sc = json.load(open(run / f"scene/{args.scene}/scene.json"))["ids"]; ids_sorted = np.array(sorted(int(i) for i in sc))
    L = np.load(run / f"scene/{args.scene}/lang_{args.lang}.npz"); emb = dict(zip(L["ids"].tolist(), L["emb"]))
    # text embeddings of the queries (SigLIP text tower, vlm env, run once and cached)
    tq = mdir / f"lang_queries_{abs(hash(tuple(args.queries))) % 10**8}.npz"
    if not tq.exists():
        code = (f"import numpy as np, torch; from transformers import AutoModel, AutoProcessor; m = AutoModel.from_pretrained('{args.model_name}', dtype=torch.float16).cuda().eval(); "
                f"p = AutoProcessor.from_pretrained('{args.model_name}'); q = {list(args.queries)!r}; "
                "t = p(text=[f'a photo of a {x}.' for x in q], padding='max_length', max_length=64, return_tensors='pt').to('cuda'); "
                "f = m.get_text_features(**t); f = (f.pooler_output if hasattr(f, 'pooler_output') else f).float(); f = f / f.norm(dim=-1, keepdim=True); "
                f"np.savez('{tq}', te=f.detach().cpu().numpy())")
        subprocess.run(["/opt/conda/envs/vlm/bin/python", "-c", code], check=True, cwd=str(Path(__file__).parent))
    te = np.load(tq)["te"]
    rel = {}                                                # query -> {id: relevancy relative to the best id}
    for q, t_ in zip(args.queries, te):
        p = {i: 1 / (1 + np.exp(-(float(L["logit_scale"]) * float(e @ t_) + float(L["logit_bias"])))) for i, e in emb.items()}
        mx = max(p.values()); rel[q] = {i: v / mx for i, v in p.items()}
        top = sorted(p.items(), key=lambda x: -x[1])[:3]
        print(f"{q}: " + ", ".join(f"{i} {sc[str(i)].get('kind', 'static')} {sc[str(i)].get('name', '')} p={v:.3g}" for i, v in top), flush=True)
    g = np.load(mdir / "gaussians.npz"); ow = g["owner"].round().astype(int)
    P = {k: torch.tensor(g[k], dtype=torch.float32, device=dev) for k in ("means", "quats", "scales", "opacities", "feat", "protos", "sh0", "shN")}
    owt = torch.tensor(ow, device=dev); poses = {i: (np.load(run / f"gsdyn/{i}/object.npz")["frames"], np.load(run / f"gsdyn/{i}/object.npz")["poses"]) for i in np.unique(ow[ow > 0])}
    def placed(t):
        m, q = P["means"].clone(), P["quats"] / P["quats"].norm(dim=1, keepdim=True); o = torch.sigmoid(P["opacities"]).clone()
        for i, (fr, ps) in poses.items():
            sel = owt == i
            if not (fr[0] <= t <= fr[-1]):
                o[sel] = 0; continue
            T = ps[int(np.argmin(np.abs(fr - t)))]; R = torch.tensor(T[:3, :3], dtype=torch.float32, device=dev)
            m[sel] = P["means"][sel] @ R.T + torch.tensor(T[:3, 3], dtype=torch.float32, device=dev)
            qq = torch.tensor(Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]], dtype=torch.float32, device=dev); q[sel] = qmul(qq[None], q[sel])
        return m, q, o
    pal = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]
    out = run / f"viewer/videos/lang_{args.model}.mp4"; nq = len(args.queries)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{(nq + 1) * W}x{W}", "-r", "10", "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(out)], stdin=subprocess.PIPE)
    with torch.no_grad():
        for t in range(0, n, args.every):
            m, q, o = placed(t); vm = torch.linalg.inv(torch.tensor(c2w[t], device=dev))[None]; Kt = torch.tensor(K, device=dev)[None]
            rgb = rasterization(m, q, torch.exp(P["scales"]), o, torch.cat([P["sh0"], P["shN"]], 1), vm, Kt, W, W, sh_degree=3, near_plane=0.05)[0][0].clamp(0, 1)
            f, a, _ = rasterization(m, q, torch.exp(P["scales"]), o, P["feat"], vm, Kt, W, W, near_plane=0.05)
            lab = ids_sorted[torch.cdist(f[0].reshape(-1, f.shape[-1]), P["protos"]).argmin(1).cpu().numpy()].reshape(W, W)
            lab[a[0, ..., 0].cpu().numpy() < 0.5] = 0
            img = (rgb.cpu().numpy() * 255).astype(np.uint8); panels = [img]
            for qq in args.queries:
                r = np.vectorize(lambda i: rel[qq].get(int(i), 0.0))(lab)
                hm = pal[(r * 255).astype(np.uint8)]; w = (r[..., None] > 0.5) * 0.6
                pn = (img * (1 - w) + hm * w).astype(np.uint8); cv2.putText(pn, qq, (8, 24), 0, 0.7, (255, 255, 255), 2); panels.append(pn)
            ff.stdin.write(np.hstack(panels).tobytes())
        ff.stdin.close(); ff.wait()
        # viewer plys: Gaussians coloured by their id's relevancy (objects at the last frame)
        from egolifter_export import write_ply
        gid = np.concatenate([ids_sorted[torch.cdist(P["feat"][s:s + 50000], P["protos"]).argmin(1).cpu().numpy()] for s in range(0, len(ow), 50000)])
        gid[ow > 0] = ow[ow > 0]
        m, q, _ = placed(n - 1); xyz, rot = m.cpu().numpy(), q.cpu().numpy(); op = g["opacities"]; keep = 1 / (1 + np.exp(-op)) >= 0.05
        vj = mdir / "viewer/gs/view.json"; v = json.load(open(vj))
        for qq in args.queries:
            r = np.array([rel[qq].get(int(i), 0.0) for i in gid]); col = pal[(r * 255).astype(np.uint8)] / 255.0
            col = np.where(r[:, None] > 0.5, col, 0.25 + 0.5 * (g["sh0"].reshape(-1, 3) * 0.28209479177387814 + 0.5).clip(0, 1) * 0.5)
            name = f"query_{qq.replace(' ', '_')}.ply"
            write_ply(mdir / "viewer/gs" / name, xyz[keep], (col[keep] - 0.5) / 0.28209479177387814, np.zeros((keep.sum(), 45)), op[keep], g["scales"][keep], rot[keep])
            if name not in v["plys"]:
                v["plys"].append(name)
        json.dump(v, open(vj, "w"))
    print(f"-> {out}, {mdir / 'viewer/gs'} query_*.ply", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--model", default="joint")
    ap.add_argument("--scene", default="scene")
    ap.add_argument("--lang", default="siglip2-so400m-patch14-384")
    ap.add_argument("--model_name", default="google/siglip2-so400m-patch14-384")
    ap.add_argument("--queries", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--every", type=int, default=3)
    main(ap.parse_args())
