"""Export a gs_refine.py model for the WebGL splat viewer (code/viewer/gs, antimatter15/splat): writes
output/<gs run>/viewer/gs/scene.splat (32 bytes per Gaussian: position, scale, RGBA from SH DC + opacity, quaternion;
most visible first) and cams.json (every --cam_stride-th frame's camera, OpenCV c2w at the frames' resolution).
Open: http://<viewer>/gs/index.html?url=/data/<gs run>/gs/scene.splat&cams=/data/<gs run>/gs/cams.json"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name; src = Path(args.output) / args.src
    g = np.load(run / "da3/gaussians.npz")
    keep = g["opacity"] >= args.min_opacity
    xyz, sc, op, q = g["means"][keep], g["scales"][keep], g["opacity"][keep], g["quats"][keep]
    rgb = g["colors"][keep]
    order = np.argsort(-(np.prod(sc, 1) * op))
    buf = np.zeros(len(order), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    buf["p"], buf["s"] = xyz[order], sc[order]
    buf["c"] = np.concatenate([(rgb[order] * 255).clip(0, 255), (op[order, None] * 255).clip(0, 255)], 1).astype(np.uint8)
    qn = q[order] / np.linalg.norm(q[order], axis=1, keepdims=True)
    buf["r"] = (qn * 128 + 128).clip(0, 255).astype(np.uint8)
    out = run / "viewer/gs"; out.mkdir(parents=True, exist_ok=True)
    buf.tofile(out / "scene.splat")
    c2w = np.loadtxt(src / "da3/camera_poses.txt").reshape(-1, 4, 4)
    W = Image.open(src / "frames/000000.jpg").size[0]
    cams = []
    for t in range(0, len(c2w), args.cam_stride):
        K = np.load(src / f"da3/results_output/frame_{t}.npz")["intrinsics"] * W / 504
        cams.append({"id": t, "img_name": f"{t:06d}", "width": W, "height": W, "position": c2w[t, :3, 3].tolist(),
                     "rotation": c2w[t, :3, :3].tolist(), "fx": float(K[0, 0]), "fy": float(K[1, 1])})
    json.dump(cams, open(out / "cams.json", "w"))
    # standard 3DGS .ply (SuperSplat / PlayCanvas viewer, code/viewer/gs/view.html): raw parameters (logit opacity,
    # log scale, wxyz rotation, SH DC + rest channel-major), the same Gaussians in the same order
    o = order
    cols = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
            + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    sh0, shN = g["sh0"][keep][o], g["shN"][keep][o].transpose(0, 2, 1).reshape(len(o), 45)
    opl = np.log(np.clip(op[o], 1e-6, 1 - 1e-6) / (1 - np.clip(op[o], 1e-6, 1 - 1e-6)))
    data = np.concatenate([xyz[o], np.zeros((len(o), 3)), sh0, shN, opl[:, None], np.log(np.maximum(sc[o], 1e-12)), qn], 1).astype("<f4")
    with open(out / "scene.ply", "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(o)}\n"
                  + "".join(f"property float {c}\n" for c in cols) + "end_header\n").encode())
        fh.write(data.tobytes())
    up = -c2w[:, :3, 1].mean(0); up /= np.linalg.norm(up)  # cameras' up (OpenCV -y), averaged: the world's up
    json.dump({"up": up.tolist(), "centre": c2w[:, :3, 3].mean(0).tolist(), "c2w": c2w[::args.cam_stride].reshape(-1, 16).round(5).tolist(),
               "frames": list(range(0, len(c2w), args.cam_stride)), "fov_y": float(2 * np.degrees(np.arctan(W / 2 / cams[0]["fy"])))},
              open(out / "view.json", "w"))
    print(f"{len(order)} Gaussians ({(out / 'scene.splat').stat().st_size / 1e6:.0f} MB), {len(cams)} cameras -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="gs run (da3/gaussians.npz)")
    ap.add_argument("--src", required=True, help="source run (poses, frames, intrinsics)")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--min_opacity", type=float, default=0.05)
    ap.add_argument("--cam_stride", type=int, default=10)
    main(ap.parse_args())
