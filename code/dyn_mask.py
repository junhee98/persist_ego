"""Dynamic masks per frame from geometry: the motion a static world would show vs the motion seen.

Per frame t and each neighbour n in t +- --gap (run frames): every pixel is lifted with t's depth and the camera poses
into n -> the pixel and depth a static scene point would have there. Seen: optical flow t -> n (--flow raft: RAFT-large, torchvision; dis: OpenCV DIS). A pixel is
inconsistent with n when the flow lands > --px px (+ --rel of the ego-motion) away from where the static point
would be. It is dynamic when inconsistent with every neighbour whose flow passes the forward-backward check there (a failed check:
left the image, occluded -> no evidence from that side); no reliable neighbour -> no decision.
Masks (their own boundary): --masks: existing SAM label maps, those >= --share dynamic. --sam: SAM prompted on the
dynamic regions themselves (connected components of the dynamic pixels, up to --prompts points each at the interior
maxima); per prompt the candidate with the best IoU with its component, kept if >= --share of it is dynamic; NMS.
Writes <run>/dyn/<tag>/frame_%06d.npz: res (min residual px, float16), pix (dynamic pixels), label (SAM label map),
dyn (labels of the dynamic masks)."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

PERSIST_EGO = Path(__file__).resolve().parents[1]


def image(run, t, S):
    return cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg")), (S, S), interpolation=cv2.INTER_AREA)


def flow_fn(kind):
    if kind == "dis":
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return lambda a, b: dis.calc(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    import torch
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    net = raft_large(weights=Raft_Large_Weights.DEFAULT).cuda().eval()
    to = lambda a: torch.from_numpy(a[..., ::-1].copy()).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
    @torch.no_grad()
    def f(a, b):
        return net(to(a), to(b))[-1][0].permute(1, 2, 0).cpu().numpy()
    return f


def sam_masks(sam, run, t, pix, args):
    """Label map of SAM masks prompted on the dynamic regions (see the module docstring)."""
    S = pix.shape[0]
    pix = ndimage.binary_opening(pix, np.ones((3, 3)))
    comp, nc = ndimage.label(pix)
    pts, cid = [], []
    for c in range(1, nc + 1):
        m = comp == c
        if m.sum() < args.min_area:
            continue
        d = ndimage.distance_transform_edt(m)
        for _ in range(args.prompts):                    # interior maxima, each suppressing its own disc
            y, x = np.unravel_index(np.argmax(d), d.shape)
            if d[y, x] < 3:
                break
            pts.append((x + 0.5, y + 0.5)); cid.append(c)
            d[(np.arange(S)[:, None] - y) ** 2 + (np.arange(S)[None] - x) ** 2 <= (2 * d[y, x]) ** 2] = 0
    lab = np.zeros((S, S), np.int64)
    if not pts:
        return lab
    img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB"); sc = img.size[0] / S
    ix = ((np.arange(S) + 0.5) * sc).astype(int)
    sam.set(img)
    try:
        M, Q, stab = sam.predict(np.array(pts) * sc, ix)
    finally:
        sam.clear()
    keep = []
    for j, c in enumerate(cid):
        cm = comp == c
        io = [(M[j, k] & cm).sum() / max((M[j, k] | cm).sum(), 1) if stab[j, k] >= 0.6 else -1 for k in range(3)]
        k = int(np.argmax(io)); m = M[j, k]
        if io[k] > 0 and (m & pix).sum() >= args.share * m.sum():
            keep.append((io[k], m))
    out = []
    for io, m in sorted(keep, key=lambda x: -x[0]):      # NMS: the better fit to its region first
        if all((m & o).sum() / max((m | o).sum(), 1) < 0.5 for o in out):
            out.append(m)
    for k, m in enumerate(sorted(out, key=lambda m: -m.sum())):   # big first, smaller on top
        lab[m] = k + 1
    return lab


def main(args):
    run = Path(args.output) / args.name; masks = Path(args.output) / (args.masks_run or args.name) / "sam_points" / args.masks
    out = run / "dyn" / args.tag; out.mkdir(parents=True, exist_ok=True)
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4); n = len(c2w)
    flow = flow_fn(args.flow)
    sam = None
    if args.sam:
        from sam_points import Sam
        sam = Sam("cuda")
    for t in range(n):
        z = np.load(run / f"da3/results_output/frame_{t}.npz"); D = z["depth"].astype(np.float64); K = z["intrinsics"].astype(np.float64)
        S = D.shape[0]; yy, xx = np.mgrid[0:S, 0:S].astype(np.float64)
        X = np.stack([(xx - K[0, 2]) / K[0, 0] * D, (yy - K[1, 2]) / K[1, 1] * D, D, np.ones_like(D)], -1)   # camera t
        g0 = image(run, t, S); res = []
        for nb in (t - args.gap, t + args.gap):
            if not 0 <= nb < n:
                continue
            P = X @ (np.linalg.inv(c2w[nb]) @ c2w[t]).T                       # into camera nb
            u = P[..., 0] / np.maximum(P[..., 2], 1e-6) * K[0, 0] + K[0, 2]; v = P[..., 1] / np.maximum(P[..., 2], 1e-6) * K[1, 1] + K[1, 2]
            g1 = image(run, nb, S); fl = flow(g0, g1); bw = flow(g1, g0)
            ex = np.clip(np.round(xx + fl[..., 0]), 0, S - 1).astype(int); ey = np.clip(np.round(yy + fl[..., 1]), 0, S - 1).astype(int)
            fb = np.hypot(fl[..., 0] + bw[ey, ex, 0], fl[..., 1] + bw[ey, ex, 1])
            unreliable = (fb > 1 + 0.05 * np.hypot(fl[..., 0], fl[..., 1])) | (xx + fl[..., 0] < 0) | (xx + fl[..., 0] >= S) | (yy + fl[..., 1] < 0) | (yy + fl[..., 1] >= S)
            ego = np.hypot(u - xx, v - yy)
            r = np.hypot(xx + fl[..., 0] - u, yy + fl[..., 1] - v) / (args.px + args.rel * ego)   # > 1: inconsistent
            r[(D <= 0) | (P[..., 2] <= 0) | unreliable] = np.nan   # no evidence
            res.append(r)
        with np.errstate(all="ignore"):
            r = np.nan_to_num(np.nanmin(res, 0)) if len(res) == 2 else res[0] * 0   # ends (one neighbour): no decision
        pix = r > 1
        lab = sam_masks(sam, run, t, pix, args) if sam else np.load(masks / f"frame_{t:06d}.npz")["label"].astype(np.int64)
        area = np.bincount(lab.ravel()); hit = np.bincount(lab.ravel(), weights=pix.ravel(), minlength=len(area))
        dyn = np.flatnonzero((hit / np.maximum(area, 1) >= args.share) & (area >= args.min_area)); dyn = dyn[dyn > 0]
        np.savez_compressed(out / f"frame_{t:06d}.npz", res=r.astype(np.float16), pix=pix, label=lab.astype(np.uint16), dyn=dyn)
        if t % 100 == 0:
            print(f"frame {t}: dynamic pixels {pix.mean():.3f}, dynamic masks {len(dyn)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run with frames, depth, poses")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--masks_run", default=None, help="run whose sam_points/<masks> to use (default --name)")
    ap.add_argument("--masks", default="sam_v3")
    ap.add_argument("--tag", default="geo")
    ap.add_argument("--flow", default="raft", choices=["raft", "dis"])
    ap.add_argument("--gap", type=int, default=2, help="neighbour frames (run frames) each side")
    ap.add_argument("--px", type=float, default=3.0, help="residual allowed (px at the working resolution)")
    ap.add_argument("--rel", type=float, default=0.15, help="+ this share of the ego-motion flow")
    ap.add_argument("--share", type=float, default=0.5, help="a mask is dynamic when this share of its pixels is")
    ap.add_argument("--sam", action="store_true", help="prompt SAM on the dynamic regions instead of using --masks")
    ap.add_argument("--prompts", type=int, default=3, help="--sam: prompts per dynamic region")
    ap.add_argument("--min_area", type=int, default=150)
    main(ap.parse_args())
