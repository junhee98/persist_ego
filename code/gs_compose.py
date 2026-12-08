"""The static scene (gs_exp.py, trained with the dynamic ids left out) and the dynamic objects (gs_dyn.py: canonical
Gaussians + a pose per sighting) rendered together. An object is placed in every frame from its first to its last
sighting; between sightings it keeps the pose of the nearest sighting (it rests, or is carried out of view).
Evaluation on the eval frames of gs_exp.py (valid / test): PSNR over the pixels that are neither people nor the
wearer's body (scene video kinds), for the static model alone and for the composition, and over the objects' pixels.
Writes output/<run>/gs/<static>/compose.json and a side-by-side video viewer/videos/compose_<static>.mp4.
usage: gs_compose.py --name <run> --static <gs_exp out> [--ids 10010 10005 ...]"""
import argparse, json, subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

PERSIST_EGO = Path(__file__).resolve().parents[1]


def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1); w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def main(args):
    from gsplat import rasterization
    dev = "cuda"; run = Path(args.output) / args.name
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4).astype(np.float32); n = len(c2w)
    W = Image.open(run / "frames/000000.jpg").size[0]
    K = np.load(run / "da3/results_output/frame_0.npz")["intrinsics"] * np.array([W / 504, W / 504, 1], np.float32)[:, None]
    g = np.load(run / "gs" / args.static / "gaussians.npz")
    st = dict(means=torch.tensor(g["means"], device=dev), quats=torch.tensor(g["quats"], device=dev), scales=torch.exp(torch.tensor(g["scales"], device=dev)),
              opac=torch.sigmoid(torch.tensor(g["opacities"], device=dev)), sh=torch.cat([torch.tensor(g["sh0"], device=dev), torch.tensor(g["shN"], device=dev)], 1))
    ids = args.ids or sorted(int(p.name) for p in (run / "gsdyn").iterdir() if (p / "object.npz").exists())
    objs = {}
    for i in ids:
        z = np.load(run / f"gsdyn/{i}/object.npz"); fr = z["frames"]
        objs[i] = dict(means=torch.tensor(z["means"], device=dev), quats=torch.tensor(z["quats"], device=dev), scales=torch.tensor(z["scales"], device=dev),
                       opac=torch.tensor(z["opacity"], device=dev), sh=torch.cat([torch.tensor(z["sh0"], device=dev)[:, None], torch.zeros(len(z["sh0"]), 15, 3, device=dev)], 1),
                       frames=fr, poses=z["poses"])
    def placed(t):
        out = []
        for i, o in objs.items():
            fr = o["frames"]
            if t < fr[0] or t > fr[-1]:
                continue
            T = o["poses"][int(np.argmin(np.abs(fr - t)))]; R = torch.tensor(T[:3, :3], dtype=torch.float32, device=dev)
            q = torch.tensor(Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]], dtype=torch.float32, device=dev)
            out.append(dict(means=o["means"] @ R.T + torch.tensor(T[:3, 3], dtype=torch.float32, device=dev), quats=qmul(q[None], o["quats"]),
                            scales=o["scales"], opac=o["opac"], sh=o["sh"]))
        return out
    def render(t, parts):
        cat = lambda k: torch.cat([p[k] for p in parts])
        o, a, _ = rasterization(cat("means"), cat("quats") / cat("quats").norm(dim=1, keepdim=True), cat("scales"), cat("opac"), cat("sh"),
                                torch.linalg.inv(torch.tensor(c2w[t], device=dev))[None], torch.tensor(K, device=dev)[None], W, W, sh_degree=3, near_plane=0.05)
        return o[0].clamp(0, 1)
    sc = json.load(open(run / f"scene/{args.scene}/scene.json"))["ids"]
    body = [int(k) for k, v in sc.items() if v.get("kind") in ("person", "own_body")]
    seen = np.arange(int(0.8 * n)); sets = {"valid": seen[2::5], "test": np.arange(int(0.8 * n), n)[::2]}
    res = {"objects": ids}
    with torch.no_grad():
        for name, sub in sets.items():
            acc = {"static": [], "compose": [], "static_obj": [], "compose_obj": []}
            for t in sub[::max(1, len(sub) // args.eval_n)]:
                t = int(t); gt = torch.tensor(np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")), device=dev).float() / 255
                sid = np.array(Image.open(run / f"scene/{args.scene}/ids/{t:06d}.png").resize((W, W), Image.NEAREST)).astype(np.int64)
                use = torch.tensor(~np.isin(sid, body), device=dev); objm = torch.tensor(np.isin(sid, ids), device=dev) & use
                for k, parts in (("static", [st]), ("compose", [st] + placed(t))):
                    r = render(t, parts); e = (r - gt) ** 2
                    acc[k].append(float(-10 * torch.log10(e[use].mean())))
                    if objm.sum() > 100:
                        acc[k + "_obj"].append(float(-10 * torch.log10(e[objm].mean())))
            res[name] = {k: float(np.mean(v)) if v else None for k, v in acc.items()} | {"frames_with_objects": len(acc["compose_obj"])}
        print(json.dumps(res), flush=True)
        json.dump(res, open(run / "gs" / args.static / "compose.json", "w"), indent=1)
        out = run / f"viewer/videos/compose_{args.static}.mp4"; S = 448
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3 * S}x{S}", "-r", "10", "-i", "-",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(out)], stdin=subprocess.PIPE)
        for t in range(0, n, 2):
            gt = np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB").resize((S, S)))
            ims = [np.array(Image.fromarray((render(t, p).cpu().numpy() * 255).astype(np.uint8)).resize((S, S))) for p in ([st], [st] + placed(t))]
            ff.stdin.write(np.hstack([gt] + ims).tobytes())
        ff.stdin.close(); ff.wait(); print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--static", required=True, help="gs_exp.py out (gs/<static>/gaussians.npz)")
    ap.add_argument("--scene", default="scene")
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--eval_n", type=int, default=40)
    main(ap.parse_args())
