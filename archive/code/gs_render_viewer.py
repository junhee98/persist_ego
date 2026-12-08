"""Rendered RGB of a gs_refine.py model as a viewer overlay tag of its source run (opaque, at the viewer's image size),
so the 2D panel can switch between the frame, the id overlays and the Gaussian rendering.
Writes output/<name>/viewer/sam31/<tag>/%06d.png (RGBA, alpha 255) + labels.json, adds <tag> to the index."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    from gsplat import rasterization
    out_root = Path(args.output); run = out_root / args.name
    g = np.load(out_root / args.gs_run / "da3/gaussians.npz")
    T = {k: torch.tensor(g[k], device="cuda").float() for k in ("means", "quats", "scales", "opacity", "sh0", "shN")}
    col = torch.cat([T["sh0"][:, None], T["shN"]], 1)
    c2w = torch.tensor(np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4), device="cuda").float()
    vdir = run / "viewer"; w, h = json.load(open(vdir / "meta.json"))["image_size"]
    out = vdir / "sam31" / args.tag; out.mkdir(parents=True, exist_ok=True)
    W = Image.open(run / "frames/000000.jpg").size[0]
    with torch.no_grad():
        for t in range(len(c2w)):
            K = np.load(run / f"da3/results_output/frame_{t}.npz")["intrinsics"].astype(np.float32) * np.array([W / 504, W / 504, 1], np.float32)[:, None]
            o, _, _ = rasterization(T["means"], T["quats"], T["scales"], T["opacity"], col, torch.linalg.inv(c2w[t:t + 1]),
                                    torch.tensor(K[None], device="cuda"), W, W, sh_degree=3)
            rgb = Image.fromarray((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
            Image.fromarray(np.dstack([np.array(rgb), np.full((h, w), 255, np.uint8)])).save(out / f"{t:06d}.png")
    json.dump({"instances": {}, "frames": {}}, open(out / "labels.json", "w"))
    idx = vdir / "sam31/index.json"
    tags = json.load(open(idx)) if idx.exists() else []
    json.dump([args.tag] + [x for x in tags if x != args.tag], open(idx, "w"))
    print(f"{len(c2w)} rendered frames -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="source run (frames, poses, viewer)")
    ap.add_argument("--gs_run", required=True, help="run with da3/gaussians.npz (gs_refine.py --out)")
    ap.add_argument("--tag", default="gs_static")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    main(ap.parse_args())
