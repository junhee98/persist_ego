"""Video of each frame's masks (sam_points/<tag>) with the MPS points it sees (da3/mps_points) projected:
white = inside a mask (>= --edge px from its border), red = within --edge px of a mask border, yellow = in no mask.
usage: mask_points_video.py <run> <tag> [--out file.mp4] [--fps 10] [--size 704]"""
import argparse, colorsys, subprocess
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("tag")
ap.add_argument("--out", default=None); ap.add_argument("--fps", type=int, default=10); ap.add_argument("--size", type=int, default=1008)
ap.add_argument("--edge", type=int, default=3, help="px at the working resolution")
ap.add_argument("--radius", type=int, default=3, help="point radius in the video (px)")
args = ap.parse_args()
run = Path(args.run); src = run / "sam_points" / args.tag; out = Path(args.out or run / f"viewer/videos/masks_points_{args.tag}.mp4")
out.parent.mkdir(parents=True, exist_ok=True)
pal = (np.array([colorsys.hls_to_rgb((i * 0.618034) % 1, 0.55, 0.75) for i in range(4096)]) * 255).astype(np.uint8)
files = sorted(src.glob("frame_[0-9]*.npz"), key=lambda p: int(p.stem.split("_")[1]))
Z = args.size
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Z}x{Z}", "-r", str(args.fps), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)], stdin=subprocess.PIPE)
stats = np.zeros(3)
for f in files:
    t = int(f.stem.split("_")[1]); lab = np.load(f)["label"].astype(np.int32); S = lab.shape[0]
    img = cv2.cvtColor(cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg")), (Z, Z), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    L = cv2.resize(lab.astype(np.uint16), (Z, Z), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    col = pal[L % 4096]; m = L > 0
    img[m] = (0.55 * img[m] + 0.45 * col[m]).astype(np.uint8)
    border = (ndimage.maximum_filter(L, 3) != ndimage.minimum_filter(L, 3)) & (ndimage.maximum_filter(L, 3) > 0)
    img[border] = (20, 20, 20)
    # distance of each working-resolution pixel to its mask's border
    edge = (ndimage.maximum_filter(lab, 3) != ndimage.minimum_filter(lab, 3))
    dist = ndimage.distance_transform_edt(~edge)
    p = run / f"da3/mps_points/frame_{t}.npz"
    if p.exists():
        z = np.load(p); u, v = z["u"].astype(int), z["v"].astype(int)
        k = lab[v, u]; near = dist[v, u] < args.edge
        cls = np.where(k == 0, 2, np.where(near, 1, 0))
        stats += np.bincount(cls, minlength=3)
        colours = np.array([(255, 255, 255), (255, 40, 40), (255, 220, 0)], np.uint8)
        x, y = ((u + 0.5) * Z / S).astype(int), ((v + 0.5) * Z / S).astype(int)
        for c in (0, 2, 1):                                 # border points on top; dark rim for contrast
            for xx, yy in zip(x[cls == c].tolist(), y[cls == c].tolist()):
                cv2.circle(img, (xx, yy), args.radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (xx, yy), args.radius, tuple(int(q) for q in colours[c]), -1, cv2.LINE_AA)
    cv2.putText(img, f"frame {t}  masks {lab.max()}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    ff.stdin.write(img.tobytes())
ff.stdin.close(); ff.wait()
print(f"{len(files)} frames -> {out}; points: inside {stats[0] / stats.sum():.2f}, border (<{args.edge} px) {stats[1] / stats.sum():.2f}, no mask {stats[2] / stats.sum():.2f}")
