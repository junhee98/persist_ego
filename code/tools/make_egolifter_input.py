"""A processed sequence in EgoLifter's Aria input format (third_party/egolifter, scene/dataset_readers/aria.py), with
only the frames of one of our runs (same frames as gs_exp.py): dataset/<ds>/processed/<seq>_ego/ with images (link),
rgb_mask.png (one channel), rgb_vignette.png (all ones: our processed images are already undistorted and keep their
vignetting, as the run's frames do), transforms.json (EgoLifter's per-frame fields), global_points.csv.gz (MPS
semidense points when the recording has them; else, Ego-Exo4D, the run's DA3 points in the processed world, marked as
exact so EgoLifter's filter keeps them) and gsa_det_none_sam (link; gen_gsa_none.py writes it).
usage: make_egolifter_input.py <run>"""
import gzip, json, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_viewer import unproject, voxel_select

PE = Path(__file__).resolve().parents[2]
run = PE / "output" / sys.argv[1]; fj = json.load(open(run / "frames/frames.json"))
seq = next((PE / "dataset").glob(f"*/processed/{fj['seq']}")); out = seq.parent / f"{fj['seq']}_ego"; out.mkdir(exist_ok=True)
Image.open(seq / "rgb_mask.png").convert("L").save(out / "rgb_mask.png")   # EgoLifter wants one channel
for f in ("images", "gsa_det_none_sam"):
    (seq / f).mkdir(exist_ok=True) if f == "gsa_det_none_sam" else None
    if not (out / f).exists():
        (out / f).symlink_to(seq / f)
S = Image.open(seq / "rgb_mask.png").size
Image.fromarray(np.full((S[1], S[0], 3), 255, np.uint8)).save(out / "rgb_vignette.png")
tf = {x["image_path"]: x for x in json.load(open(seq / "transforms.json"))["frames"]}
frames = [dict(tf[fr["src_image"]], camera_name="rgb", device=0, exposure_duration_s=1.0, gain=1.0, mask_subpath="rgb_mask.png",
               vignette_subpath="rgb_vignette.png") for fr in fj["frames"]]
json.dump({"camera_model": "pinhole", "frames": frames}, open(out / "transforms.json", "w"))
semi = list((seq.parents[1] / "raw").glob(f"{fj['seq']}_M*/mps/slam/semidense_points.csv.gz"))
if (seq / "global_points.csv.gz").exists() or semi:
    src = seq / "global_points.csv.gz" if (seq / "global_points.csv.gz").exists() else semi[0]
    if not (out / "global_points.csv.gz").exists():
        (out / "global_points.csv.gz").symlink_to(src)
    print(f"{len(frames)} frames, MPS points {src} -> {out}")
else:                                                       # no MPS points: the run's DA3 points, run world -> processed world
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4); q = np.array([np.array(f["transform_matrix"])[:3, 3] for f in frames])
    p = c2w[:, :3, 3]; mq, mp = q.mean(0), p.mean(0); U, D, Vt = np.linalg.svd((q - mq).T @ (p - mp) / len(p))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt; sc = np.trace(np.diag(D) @ E) / ((p - mp) ** 2).sum(1).mean()
    pts = []
    for t in range(0, len(c2w), 3):
        z = np.load(run / f"da3/results_output/frame_{t}.npz"); d = z["depth"]; gv, gu = np.mgrid[2:d.shape[0]:4, 2:d.shape[1]:4]
        m = d[gv, gu] > 0; pts.append(unproject(d, z["intrinsics"], c2w[t])[gv, gu][m])
    pts = np.concatenate(pts); pts = pts[voxel_select(pts, 0.02)]; pts = sc * (pts - mp) @ R.T + mq
    with gzip.open(out / "global_points.csv.gz", "wt") as fh:
        fh.write("uid,graph_uid,px_world,py_world,pz_world,inv_dist_std,dist_std\n")
        for i, x in enumerate(pts):
            fh.write(f"{i},da3,{x[0]:.6f},{x[1]:.6f},{x[2]:.6f},0,0\n")
    print(f"{len(frames)} frames, {len(pts)} DA3 points (processed <- run scale {sc:.4f}, centre residual "
          f"{np.median(np.linalg.norm(sc * (p - mp) @ R.T + mq - q, axis=1)):.4f}) -> {out}")
