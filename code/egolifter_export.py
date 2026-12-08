"""An EgoLifter checkpoint (third_party/egolifter) for the splat viewer (viewer/gs/view.html): writes
output/<out>/viewer/gs/scene.ply (RGB), scene_feat.ply (the 16-d instance feature, 3-d PCA as colour) and, for
model=persist, scene_id.ply (each Gaussian's global id from the id head, id colours as in viewer/4d.html), ids.npy, and
view.json (EgoLifter's world is ADT's: y up; cameras: transforms.json, OpenCV c2w)."""

import argparse
import colorsys
import json
from pathlib import Path

import numpy as np
import torch

PERSIST_EGO = Path(__file__).resolve().parents[1]
C0 = 0.28209479177387814


def write_ply(path, xyz, dc, rest, op_logit, log_scale, rot):
    cols = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
            + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    data = np.concatenate([xyz, np.zeros_like(xyz), dc, rest, op_logit[:, None], log_scale, rot], 1).astype("<f4")
    with open(path, "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(xyz)}\n"
                  + "".join(f"property float {c}\n" for c in cols) + "end_header\n").encode())
        fh.write(data.tobytes())


def id_rgb(ids):
    """viewer/4d.html's idColor: golden-ratio hue, s 0.75, l 0.55; 0 grey."""
    out = np.full((len(ids), 3), 0.45)
    for i in np.unique(ids[ids > 0]):
        out[ids == i] = colorsys.hls_to_rgb((i * 0.618034) % 1, 0.55, 0.75)
    return out


def main(args):
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    g = lambda k: sd[f"gaussians._{k}"].float().numpy()
    xyz, op = g("xyz"), g("opacity").reshape(-1)
    keep = 1 / (1 + np.exp(-op)) >= args.min_opacity
    xyz, op = xyz[keep], op[keep]
    dc = g("features_dc").reshape(len(keep), 3)[keep]
    rest = g("features_rest").reshape(len(keep), 15, 3)[keep].transpose(0, 2, 1).reshape(-1, 45)
    sc, rot, f = g("scaling")[keep], g("rotation")[keep], g("features_extra")[keep]
    rot = rot / np.linalg.norm(rot, axis=1, keepdims=True)
    out = Path(args.output) / args.out / "viewer"; (out / "gs").mkdir(parents=True, exist_ok=True)
    write_ply(out / "gs/scene.ply", xyz, dc, rest, op, sc, rot)
    z = np.zeros_like(rest)
    fc = f - f.mean(0); _, _, Vt = np.linalg.svd(fc[np.random.default_rng(0).choice(len(fc), min(len(fc), 200000), replace=False)], full_matrices=False)
    p = fc @ Vt[:3].T; p = (p - np.percentile(p, 2, 0)) / (np.percentile(p, 98, 0) - np.percentile(p, 2, 0) + 1e-9)
    write_ply(out / "gs/scene_feat.ply", xyz, (p.clip(0, 1) - 0.5) / C0, z, op, sc, rot)
    files = ["scene.ply", "scene_feat.ply"]
    if "id_head.weight" in sd:
        logit = f @ sd["id_head.weight"].float().numpy().T + sd["id_head.bias"].float().numpy()
        prob = np.exp(logit - logit.max(1, keepdims=True)); prob /= prob.sum(1, keepdims=True)
        ids = np.where(prob.max(1) >= args.min_prob, prob.argmax(1), 0)
        np.save(out / "gs/ids.npy", ids)
        write_ply(out / "gs/scene_id.ply", xyz, (id_rgb(ids) - 0.5) / C0, z, op, sc, rot)
        files.append("scene_id.ply")
        print(f"ids: {len(np.unique(ids[ids > 0]))} distinct, {np.mean(ids > 0):.2f} of Gaussians assigned (p >= {args.min_prob})")
    tf = json.load(open(PERSIST_EGO / "dataset/adt/processed" / args.seq / "transforms.json"))["frames"]
    tf = sorted([t for t in tf if t["camera_name"] == "rgb"], key=lambda t: t["image_path"])[::args.cam_stride]
    c2w = np.array([t["transform_matrix"] for t in tf])
    json.dump({"up": [0, 1, 0], "centre": c2w[:, :3, 3].mean(0).tolist(), "c2w": c2w.reshape(-1, 16).round(5).tolist(),
               "frames": list(range(len(tf))), "fov_y": float(2 * np.degrees(np.arctan(tf[0]["h"] / 2 / tf[0]["fy"]))),
               "plys": files}, open(out / "gs/view.json", "w"))
    if not (out / "meta.json").exists():                   # listed by serve_viewer.py's seqs.json
        json.dump({"seq": args.out, "splat_only": True}, open(out / "meta.json", "w"))
    print(f"{len(xyz)} Gaussians -> {out / 'gs'}: {files}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seq", required=True, help="processed ADT sequence (cameras)")
    ap.add_argument("--out", required=True, help="output/<out>/viewer/gs")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--min_opacity", type=float, default=0.05)
    ap.add_argument("--min_prob", type=float, default=0.5, help="id head probability needed to assign an id")
    ap.add_argument("--cam_stride", type=int, default=30)
    main(ap.parse_args())
