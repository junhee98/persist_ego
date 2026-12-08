"""Video of dyn_mask.py output: | RGB + dynamic SAM masks (red, own colour outline) | residual / allowed (0 -> 3, turbo) |
GT check: predicted only red, GT dynamic only green, both yellow (GT = objects moving > 1 cm over t +- gap, + person;
for tracks: objects that ever move > 5 cm, + person; diagnosis only).
With dyn_track.py output (dyn/<tag> has tracks.json) the left panel colours each track, labelled id and m(oving) / r(est).
usage: dyn_video.py <run> <tag> [--gap 2] [--fps 10] [--out file.mp4]"""
import argparse, collections, csv, json, subprocess, sys
from pathlib import Path
import colorsys
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_sam31 import load_gt_mask

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("tag"); ap.add_argument("--gap", type=int, default=2)
ap.add_argument("--fps", type=int, default=10); ap.add_argument("--res", default="fb2sam", help="tracks: dyn/<res> for the residual panel"); ap.add_argument("--out", default=None)
args = ap.parse_args()
O = Path(__file__).resolve().parents[2] / "output"; run = O / args.run
out = Path(args.out or run / f"viewer/videos/dyn_{args.tag}.mp4"); out.parent.mkdir(parents=True, exist_ok=True)
fj = json.load(open(run / "frames/frames.json")); F = fj["frames"]; seq = next((Path(__file__).resolve().parents[2] / "dataset").glob(f"*/processed/{fj['seq']}"))
tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
has_gt = (seq / "instances.json").exists()                  # ADT: GT panel; AEA / Ego-Exo4D: none
inst = json.load(open(seq / "instances.json")) if has_gt else {}; person = {int(k) for k, v in inst.items() if v["category"] == "person"}
pos = collections.defaultdict(dict)
for r in (csv.DictReader(open(seq / "scene_objects.csv")) if has_gt else []):
    if int(r["timestamp[ns]"]) >= 0: pos[int(r["object_uid"])][int(r["timestamp[ns]"])] = np.array([float(r[f"t_wo_{a}[m]"]) for a in "xyz"])
ts = {g: (np.array(sorted(p)), np.stack([p[k] for k in sorted(p)])) for g, p in pos.items() if len(p) > 1}
at = lambda g, t: ts[g][1][np.argmin(np.abs(ts[g][0] - t))]
ever = {g for g in ts if np.linalg.norm(ts[g][1] - ts[g][1][0], axis=1).max() > 0.05}   # tracks: objects that ever move
S = 504; W = 3 * S
tracked = (run / f"dyn/{args.tag}/tracks.json").exists()
pal = (np.array([colorsys.hls_to_rgb((i * 0.618034) % 1, 0.55, 0.85) for i in range(1024)])[:, ::-1] * 255).astype(np.uint8)
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{S}", "-r", str(args.fps), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(out)], stdin=subprocess.PIPE)
for t in range(len(list((run / f"dyn/{args.tag}").glob("frame_*.npz")))):
    z = dict(np.load(run / f"dyn/{args.tag}/frame_{t:06d}.npz"))
    img = cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg")), (S, S), interpolation=cv2.INTER_AREA)
    a = img.copy()
    if tracked:
        L = z["label"].astype(int); dm = L > 0; ids = [int(i) for i in np.unique(L[dm])]
        if "hand" in z:                                    # hands (their own class): white
            hm = z["hand"].astype(bool); a[hm] = (0.4 * a[hm] + 0.6 * 255).astype(np.uint8)
        a[dm] = (0.45 * a[dm] + 0.55 * pal[L[dm] % 1024]).astype(np.uint8)
        for i in ids:
            ys, xs = np.nonzero(L == i)
            cv2.putText(a, f"{i}{'m' if i in z['moving'] else 'r'}", (int(xs.mean()) - 10, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        z = {"label": L, "dyn": ids, "res": np.load(run / f"dyn/{args.res}/frame_{t:06d}.npz")["res"]}
    else:
        dm = np.isin(z["label"], z["dyn"])
        a[dm] = (0.45 * a[dm] + 0.55 * np.array((40, 40, 255))).astype(np.uint8)
    for k in z["dyn"]:
        cs, _ = cv2.findContours((z["label"] == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(a, cs, -1, (255, 255, 255), 1)
    b = cv2.applyColorMap((np.clip(z["res"].astype(np.float32) / 3, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    if not has_gt:
        c = img.copy(); frame = np.hstack([a, b, c])
        for x, s_ in ((8, f"frame {t}  {'tracks' if tracked else 'dynamic masks'} {len(z['dyn'])}"), (S + 8, "residual / allowed (red > 1)"), (2 * S + 8, "RGB (no GT)")):
            cv2.putText(frame, s_, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        ff.stdin.write(frame.tobytes()); continue
    gt = load_gt_mask(seq, tf[F[t]["src_image"]]["segmentation_path"], fj["crop_box"], 1); ix = np.arange(S) * gt.shape[0] // S; gt = gt[ix][:, ix]
    lo, hi = F[max(0, t - args.gap)]["timestamp"], F[min(len(F) - 1, t + args.gap)]["timestamp"]
    G = np.isin(gt, list((ever if tracked else {g for g in ts if np.linalg.norm(at(g, hi) - at(g, lo)) > 0.01}) | person))
    c = (0.35 * img).astype(np.uint8)
    for m, col in ((dm & ~G, (40, 40, 255)), (G & ~dm, (60, 220, 60)), (dm & G, (0, 230, 255))):
        c[m] = (0.4 * c[m] + 0.6 * np.array(col)).astype(np.uint8)
    frame = np.hstack([a, b, c])
    for x, s in ((8, f"frame {t}  {'tracks' if tracked else 'dynamic masks'} {len(z['dyn'])}"), (S + 8, "residual / allowed (red > 1)"), (2 * S + 8, "GT: red pred only, green GT only, yellow both")):
        cv2.putText(frame, s, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    ff.stdin.write(frame.tobytes())
ff.stdin.close(); ff.wait(); print(f"{len(F)} frames -> {out}")
