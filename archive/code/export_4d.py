"""4D viewer data (viewer/4d.html): the MPS points each frame sees (mps_depth.frame_points), with their RGB colour and
the linker's id at their pixel, plus the camera poses. Writes <run>/viewer/4d/: meta.json, xyz.bin (int16 cm, display
frame: up = +y, centred on the camera path), rgb.bin (uint8), ids.bin (uint16); points in frame order."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mps_depth import add_args, frame_points

from export_viewer import S


def masks(run, tag, sam, out):
    """Per frame masks/<t>.png (504 px): R, G = the linker's id (R x 256 + G), B = SAM mask label mod 256 (outlines)."""
    (out / "masks").mkdir(exist_ok=True)
    for f in sorted((run / f"sam31/{tag}/merged/ids").glob("*.png")):
        ids = np.array(Image.open(f).resize((S, S), Image.NEAREST)).astype(np.uint16)
        lab = np.load(run / f"sam_points/{sam}/frame_{f.stem}.npz")["label"]
        Image.fromarray(np.stack([ids >> 8, ids & 255, lab % 256], -1).astype(np.uint8)).save(out / f"masks/{int(f.stem):06d}.png")


def main(args):
    run = Path(args.output) / args.src; out = run / "viewer/4d"; out.mkdir(parents=True, exist_ok=True)
    masks(run, args.tag, args.sam, out)
    if args.masks_only:
        return
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
    up = -c2w[:, :3, 1].mean(0); up /= np.linalg.norm(up)  # cameras' up (OpenCV -y), averaged: the world's up
    f = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0]); f /= np.linalg.norm(f)
    Rd = np.stack([np.cross(up, f), up, f])                # world -> display rotation (rows: x, y=up, z)
    ctr = c2w[:, :3, 3].mean(0)
    disp = lambda X: (X - ctr) @ Rd.T
    tr = json.load(open(run / f"sam31/{args.tag}/merged/tracks.json"))
    xyz, rgb, ids, counts = [], [], [], []
    for t, u, v, z, W, _ in frame_points(args):
        img = np.array(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")); F = img.shape[0] / S
        iu, iv = np.minimum((u * F + F / 2).astype(int), img.shape[0] - 1), np.minimum((v * F + F / 2).astype(int), img.shape[0] - 1)
        idm = np.array(Image.open(run / f"sam31/{args.tag}/merged/ids/{t:06d}.png"))
        xyz.append(np.round(disp(W) * 100).astype(np.int16)); rgb.append(img[iv, iu]); ids.append(idm[iv, iu].astype(np.uint16))
        counts.append(len(W))
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}: {int(np.median(counts))} points/frame", flush=True)
    for nm, a in (("xyz", xyz), ("rgb", rgb), ("ids", ids)):
        np.concatenate(a).tofile(out / f"{nm}.bin")
    P = c2w.copy(); P[:, :3, :3] = Rd @ c2w[:, :3, :3]; P[:, :3, 3] = disp(c2w[:, :3, 3])
    K = np.load(run / "da3/results_output/frame_0.npz")["intrinsics"]
    json.dump({"tag": args.tag, "counts": counts, "c2w": np.round(P[:, :3, :4], 5).reshape(len(P), -1).tolist(),
               "K": K.tolist(), "size": S, "moved_ids": tr.get("moved_ids", [])}, open(out / "meta.json", "w"))
    print(f"{sum(counts)} points, {len(counts)} frames -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--masks_only", action="store_true", help="only (re)write masks/")
    ap.add_argument("--tag", default="lean6_final", help="sam31/<tag>: ids")
    main(ap.parse_args())
