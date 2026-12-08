"""Video of the multi-view pipeline per frame: input (+ the describer's nouns) | text-prompted SAM 3 masks (sam_text.py) |
geometry (mv_geom.py: known grey, new green, changed red, ignore blue, visible anchors white) | linked ids (mv_assoc.py,
viewer colours, object nouns) | GT instances. -> <run>/viewer/videos/<out>.mp4 (viewer: /data/<run>/videos/<out>.mp4)."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from eval_sam31 import load_gt_mask
from export_sam31_viewer import color

PERSIST_EGO = Path(__file__).resolve().parents[1]
S, G = 504, 252


def text(img, s, y, scale=0.55, x=8):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def overlay(img, lab, cols, title):
    m = lab > 0
    o = img.copy()
    o[m] = (0.45 * img[m] + 0.55 * cols[lab[m]]).astype(np.uint8)
    e = np.zeros_like(m); e[1:] |= lab[1:] != lab[:-1]; e[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    o[e] = 255
    text(o, title, 22, 0.6)
    return o


def main(args):
    run = Path(args.output) / args.name
    fj = json.load(open(run / "frames/frames.json"))
    seq = Path(args.dataset) / fj["seq"]
    tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    inst = json.load(open(seq / "instances.json"))
    desc = json.load(open(run / "describer" / f"{args.desc}.json"))
    calls = sorted(int(k) for k in desc if not k.startswith("_"))
    names = {int(k): v["label"] for k, v in json.load(open(run / "sam31" / args.tag / "merged/tracks.json"))["instances"].items()}
    rng = np.random.default_rng(0)
    pal = rng.integers(40, 255, (65536, 3)).astype(np.uint8)
    idcol = np.array([color(i)[::-1] for i in range(65536)], np.uint8)             # viewer colours (BGR)
    sel = ((np.arange(S) + 0.5) * 910 / S).astype(int)
    vdir = run / "viewer/videos"; vdir.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{5 * S}x{S}",
                           "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart",
                           str(vdir / f"{args.out}.mp4")], stdin=subprocess.PIPE)
    n = len(fj["frames"])
    for t in range(n):
        img = cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg")), (S, S), interpolation=cv2.INTER_AREA)
        z = np.load(run / f"sam_text/{args.src}/frame_{t:06d}.npz")
        g = np.load(run / f"geom/frame_{t:06d}.npz")
        ids = cv2.resize(cv2.imread(str(run / f"sam31/{args.tag}/merged/ids/{t:06d}.png"), cv2.IMREAD_UNCHANGED), (S, S),
                         interpolation=cv2.INTER_NEAREST).astype(np.int64)
        # input + nouns
        inp = img.copy(); text(inp, f"frame {t}", 22, 0.6)
        nouns = sorted(set().union(*[desc[str(k)] for k in [k for k in calls if k <= t][-2:]]))
        lines, cur = [], "nouns:"
        for w in nouns:
            if len(cur) + len(w) > 52:
                lines.append(cur); cur = " "
            cur += " " + w + ","
        lines.append(cur.rstrip(","))
        for i, s in enumerate(lines[-6:]):
            text(inp, s, S - 12 - 20 * (len(lines[-6:]) - 1 - i), 0.45)
        # masks
        lab = z["label"].astype(np.int64)
        p1 = overlay(img, lab, pal, f"describer + SAM 3: {lab.max()} masks")
        # geometry
        cls = np.kron(g["cls"], np.ones((2, 2), np.uint8))
        geo = (0.35 * img).astype(np.uint8)
        for c, col in ((1, (150, 150, 150)), (2, (60, 200, 60)), (3, (60, 60, 230))):
            geo[cls == c] = (0.4 * img[cls == c] + 0.6 * np.array(col)).astype(np.uint8)
        geo[z["ignore"]] = (0.4 * img[z["ignore"]] + 0.6 * np.array((200, 120, 40))).astype(np.uint8)
        for u, v in g["a_uv"].astype(int):
            cv2.circle(geo, (int(u), int(v)), 1, (255, 255, 255), -1)
        k_, nw, ch = (g["cls"] == 1).mean(), (g["cls"] == 2).mean(), (g["cls"] == 3).mean()
        text(geo, f"known {k_:.0%} / new {nw:.0%} / changed {ch:.1%}", 22, 0.55)
        text(geo, f"{len(g['views'])} views, {len(g['a_idx'])} anchors", 44, 0.5)
        # linked ids + nouns
        p3 = overlay(img, ids, idcol, f"linked ids: {len(np.unique(ids[ids > 0]))}")
        for i in np.unique(ids[ids > 0]):
            ys, xs = np.nonzero(ids == i)
            if len(ys) > 600 and names.get(int(i)):
                text(p3, f"{i}:{names[int(i)]}", int(np.median(ys)), 0.38, max(0, int(np.median(xs)) - 30))
        # GT (room shell included)
        gt = load_gt_mask(seq, tf[fj["frames"][t]["src_image"]]["segmentation_path"], fj["crop_box"], 1)
        gid, inv = np.unique(gt, return_inverse=True)
        okg = np.array([str(int(x)) in inst and inst[str(int(x))]["category"] != "person" for x in gid])
        gl = np.where(okg[inv], inv + 1, 0).reshape(gt.shape)[sel][:, sel]
        p4 = overlay(img, gl, pal, "GT")
        ff.stdin.write(np.ascontiguousarray(np.hstack([inp, p1, geo, p3, p4])).tobytes())
    ff.stdin.close(); ff.wait()
    print(f"-> {vdir / args.out}.mp4  (/data/{args.name}/videos/{args.out}.mp4)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_mv")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--desc", default="qwen35_9b")
    ap.add_argument("--src", default="desc_qwen35_9b")
    ap.add_argument("--tag", default="desc_qwen35_9b_obj")
    ap.add_argument("--out", default="mv_pipeline")
    main(ap.parse_args())
