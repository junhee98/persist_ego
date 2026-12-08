"""What SAM is given and what it returns in dyn_track.py (run with --debug), one frame per video frame:
| input: per SAM call the box (track colour; solid = a candidate kept, dashed = none), the flow-carried last mask
  (white outline), the reference while moving (orange: the dynamic pixels in the box), positive points (green) and
  negative points (red) |
| SAM's 3 candidates per call (outlines: 0 cyan, 1 magenta, 2 yellow; the kept one thick) |
| output: the frame's tracks (filled, id + m / r) |
usage: dyn_box_video.py <run> <tag> [--fps 10] [--out file.mp4]"""
import argparse, collections, colorsys, re, subprocess
from pathlib import Path
import cv2, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("tag"); ap.add_argument("--fps", type=int, default=10)
ap.add_argument("--out", default=None)
args = ap.parse_args()
run = Path(__file__).resolve().parents[2] / "output" / args.run; d = run / "dyn" / args.tag
out = Path(args.out or run / f"viewer/videos/dynbox_{args.tag}.mp4"); out.parent.mkdir(parents=True, exist_ok=True)
pal = (np.array([colorsys.hls_to_rgb((i * 0.618034) % 1, 0.55, 0.85) for i in range(1024)])[:, ::-1] * 255).astype(np.uint8)
calls = collections.defaultdict(list)
for f in (d / "debug").glob("*.npz"):
    t, i, n = map(int, re.match(r"t(\d+)_id(\d+)_(\d+)", f.stem).groups()); calls[t].append((n, i, f))
S = 504; KC = [(255, 255, 0), (255, 0, 255), (0, 255, 255)]


def dashed_rect(img, x0, y0, x1, y1, col, on):
    if on:
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 2); return
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        L = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        for s in range(0, L, 12):
            p = lambda u: (int(a[0] + (b[0] - a[0]) * u / max(L, 1)), int(a[1] + (b[1] - a[1]) * u / max(L, 1)))
            cv2.line(img, p(s), p(min(s + 6, L)), col, 2)


def outline(img, m, col, w):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(img, cs, -1, col, w)


n = len(list(d.glob("frame_*.npz")))
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{3 * S}x{S}", "-r", str(args.fps), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(out)], stdin=subprocess.PIPE)
for t in range(n):
    img = cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg")), (S, S), interpolation=cv2.INTER_AREA)
    A, B = (0.6 * img).astype(np.uint8), (0.6 * img).astype(np.uint8)
    for _, i, f in sorted(calls.get(t, [])):
        z = np.load(f); col = tuple(int(c) for c in pal[i % 1024]); ch = int(z["chosen"])
        prev = np.unpackbits(z["prev"])[:S * S].reshape(S, S).astype(bool)
        M = np.unpackbits(z["cands"])[:3 * S * S].reshape(3, S, S).astype(bool)
        x0, y0, x1, y1 = [int(round(v)) for v in z["box"]]
        outline(A, prev, (255, 255, 255), 1); dashed_rect(A, x0, y0, x1, y1, col, ch >= 0)
        if "ref" in z.files:                               # the reference the candidate was matched to (orange)
            ref = np.unpackbits(z["ref"])[:S * S].reshape(S, S).astype(bool)
            if (ref != prev).any(): outline(A, ref, (0, 140, 255), 2)
        for x, y in z["pts"]: cv2.circle(A, (int(x), int(y)), 4, (0, 220, 0), -1)
        for x, y in z["neg"]: cv2.circle(A, (int(x), int(y)), 4, (0, 0, 255), -1)
        cv2.putText(A, f"{i}{'' if ch >= 0 else ' x'}", (max(x0, 2), max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        for k in range(3):
            outline(B, M[k], KC[k], 3 if k == ch else 1)
        cv2.putText(B, f"{i}: stab " + " ".join(f"{s:.2f}" for s in z["stab"]) + f" -> {ch if ch >= 0 else 'none'}",
                    (8, 44 + 18 * (i % 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    L = np.load(d / f"frame_{t:06d}.npz"); lab = L["label"].astype(int); C = img.copy(); m = lab > 0
    if "hand" in L.files:                                  # hands (their own class): white
        hm = L["hand"].astype(bool); C[hm] = (0.4 * C[hm] + 0.6 * 255).astype(np.uint8)
    C[m] = (0.45 * C[m] + 0.55 * pal[lab[m] % 1024]).astype(np.uint8)
    for i in np.unique(lab[m]):
        ys, xs = np.nonzero(lab == i)
        cv2.putText(C, f"{i}{'m' if i in L['moving'] else 'r'}", (int(xs.mean()) - 10, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    frame = np.hstack([A, B, C])
    for x, s in ((8, f"frame {t}  SAM input: box / carried mask / points"), (S + 8, "SAM 3 candidates (kept = thick)"), (2 * S + 8, "tracks (output)")):
        cv2.putText(frame, s, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    ff.stdin.write(frame.tobytes())
ff.stdin.close(); ff.wait(); print(f"{n} frames -> {out}")
