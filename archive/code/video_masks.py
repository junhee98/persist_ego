"""Video of the per-frame SAM masks (sam_points.py label maps), before they are linked into 3D objects.

Panels side by side per frame: RGB with the visible 3D prompts (yellow) | one panel per --tags run (label map over the
dimmed image, prompts whose mask was kept as white dots). A region is colored by the lowest 3D prompt id among the kept
prompts inside it, so the same 3D prompt gets the same color in every frame.
Writes output/<name>/viewer/videos/<out>.mp4 (served by serve_viewer.py at /data/<name>/videos/<out>.mp4).
"""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504


def color(i):
    h = (int(i) * 0.61803398875) % 1.0
    return cv2.cvtColor(np.uint8([[[int(h * 180), 190, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()


def label(im, text):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    im[:h + 16, :w + 14] = (im[:h + 16, :w + 14] * 0.3).astype(np.uint8)
    cv2.putText(im, text, (7, h + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


def panel(img, z, title):
    lab, uv, idx, kept = z["label"], z["uv"].astype(int).clip(0, S - 1), z["idx"], z["kept"]
    out = (img * 0.35).astype(np.uint8)
    p_in = lab[uv[:, 1], uv[:, 0]]
    for k in np.unique(lab[lab > 0]):
        own = idx[kept & (p_in == k)]
        m = lab == k
        out[m] = (0.45 * img[m] + 0.55 * np.array(color(own.min() if len(own) else 100000 + k))).astype(np.uint8)
    for u, v in uv[kept]:
        cv2.circle(out, (int(u), int(v)), 2, (255, 255, 255), -1, cv2.LINE_AA)
    label(out, f"{title}: {len(np.unique(lab[lab > 0]))} masks")
    return out


def main(args):
    run = Path(args.output) / args.name
    vdir = run / "viewer" / "videos"
    vdir.mkdir(parents=True, exist_ok=True)
    n = len(list((run / "sam_points" / args.tags[0]).glob("frame_*.npz")))
    W = S * (1 + len(args.tags))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{S}",
                           "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                           "-movflags", "+faststart", str(vdir / f"{args.out}.mp4")], stdin=subprocess.PIPE)
    for t in range(n):
        img = cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg")), (S, S), interpolation=cv2.INTER_AREA)
        zs = [np.load(run / "sam_points" / tag / f"frame_{t:06d}.npz") for tag in args.tags]
        rgb = img.copy()
        for u, v in zs[0]["uv"].astype(int).clip(0, S - 1):
            cv2.circle(rgb, (int(u), int(v)), 1, (0, 255, 255), -1)
        label(rgb, f"frame {t}: {len(zs[0]['idx'])} visible prompts")
        tiles = [rgb] + [panel(img, z, name) for z, name in zip(zs, args.names)]
        ff.stdin.write(np.ascontiguousarray(np.hstack(tiles)).tobytes())
    ff.stdin.close(); ff.wait()
    print(f"-> {vdir / args.out}.mp4  (/data/{args.name}/videos/{args.out}.mp4)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tags", nargs="+", default=["sam_fps10cm"])
    ap.add_argument("--names", nargs="+", default=["SAM masks"])
    ap.add_argument("--out", default="masks_sam_fps10cm")
    ap.add_argument("--fps", type=int, default=10)
    main(ap.parse_args())
