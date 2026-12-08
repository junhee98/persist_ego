"""Video of merge_scene.py output: | RGB + every id (static ids pale, others strong, labelled) | kinds |.
Kinds: static grey, own_body white, person red, wearer_object green, other_object orange, moved_unseen blue.
usage: scene_video.py <run> [--tag scene] [--fps 10]"""
import argparse, colorsys, json, subprocess
from pathlib import Path
import cv2, numpy as np
from PIL import Image

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--tag", default="scene"); ap.add_argument("--fps", type=int, default=10)
args = ap.parse_args()
run = Path(__file__).resolve().parents[2] / "output" / args.run; d = run / "scene" / args.tag
info = {int(k): v for k, v in json.load(open(d / "scene.json"))["ids"].items()}
KC = {"static": (150, 150, 150), "own_body": (255, 255, 255), "person": (60, 60, 255), "wearer_object": (60, 220, 60),
      "other_object": (0, 150, 255), "moved_unseen": (255, 120, 40)}
pal = (np.array([colorsys.hls_to_rgb((i * 0.618034) % 1, 0.55, 0.85) for i in range(4096)])[:, ::-1] * 255).astype(np.uint8)
S = 504; out = run / f"viewer/videos/scene_{args.tag}.mp4"; out.parent.mkdir(parents=True, exist_ok=True)
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * S}x{S}", "-r", str(args.fps), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(out)], stdin=subprocess.PIPE)
n = len(list((d / "ids").glob("*.png")))
for t in range(n):
    ids = np.array(Image.open(d / f"ids/{t:06d}.png").resize((S, S), Image.NEAREST)).astype(np.int64)
    img = cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg")), (S, S), interpolation=cv2.INTER_AREA)
    a, b = img.copy(), (0.35 * img).astype(np.uint8)
    st = (ids > 0) & (ids < 10000); a[st] = (0.6 * a[st] + 0.4 * pal[ids[st] % 4096]).astype(np.uint8)
    for i in np.unique(ids[ids >= 10000]):
        m = ids == i; k = info.get(int(i), {}).get("kind", "static")
        a[m] = (0.35 * a[m] + 0.65 * pal[(i * 7) % 4096]).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(a, cs, -1, KC[k], 2)
        ys, xs = np.nonzero(m); cv2.putText(a, f"{info.get(int(i), {}).get('name', '')[:10]}", (int(xs.mean()) - 25, int(ys.mean())), 0, 0.45, (255, 255, 255), 1)
    for k, c in KC.items():
        m = np.isin(ids, [i for i, v in info.items() if v.get("kind") == k]) if k != "static" else st
        b[m] = (0.3 * b[m] + 0.7 * np.array(c)).astype(np.uint8)
    for j, (k, c) in enumerate(KC.items()):
        cv2.putText(b, k, (S - 150, 20 + 18 * j), 0, 0.45, c, 1)
    cv2.putText(a, f"frame {t}", (8, 20), 0, 0.55, (255, 255, 0), 2)
    ff.stdin.write(np.hstack([a, b]).tobytes())
ff.stdin.close(); ff.wait(); print(f"{n} frames -> {out}")
