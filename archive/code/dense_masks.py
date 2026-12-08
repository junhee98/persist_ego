"""Dense per-frame SAM 3 masks from a grid of point prompts (SAM's automatic-mask recipe), no 3D prompts.

Per frame: prompts every --step px (working resolution) inside the valid-pixel mask; per prompt the candidate with the
best predicted IoU among those with stability >= --min_stab, kept if its predicted IoU >= --min_iou; mask NMS (IoU >=
--nms, higher predicted IoU kept); label map painted big first, smaller on top. Writes sam_points/<tag>/frame_t.npz:
label (S x S), q (predicted IoU per label), s2 (mask-pooled SAM 3 tracker features per label)."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from export_viewer import load_valid_mask
from sam_points import S, Sam

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name; out = run / "sam_points" / args.tag; out.mkdir(parents=True, exist_ok=True)
    valid = load_valid_mask(run / "valid_mask.png", S, S)
    g = np.arange(args.step // 2, S, args.step)
    gu, gv = np.meshgrid(g, g); ok = valid[gv, gu]
    uv = np.stack([gu[ok], gv[ok]], 1).astype(np.float32)
    sam = Sam("cuda")
    n = len(list((run / "frames").glob("*.jpg")))
    frames = range(args.shard, n, args.nshards) if not args.frames else [t for t in range(*args.frames) if t % args.nshards == args.shard]
    for t in frames:
        img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")
        ix = ((np.arange(S) + 0.5) * img.size[0] / S).astype(int); sc = img.size[0] / S
        sam.set(img)
        try:
            mq = [sam.predict(uv[b:b + args.batch] * sc, ix, best=args.min_stab) for b in range(0, len(uv), args.batch)]
            m, q = torch.cat([x[0] for x in mq]), torch.cat([x[1] for x in mq])
            area = m.sum((1, 2)); order = torch.nonzero((q >= args.min_iou) & (area > 0)).flatten()
            order = order[torch.argsort(-q[order], stable=True)]
            kept = []
            if len(order):
                small = m[order][:, ::4, ::4].reshape(len(order), -1).float()
                inter = small @ small.T; a = small.sum(1)
                dup = (inter / torch.clamp(a[:, None] + a[None] - inter, min=1) >= args.nms).cpu().numpy()
                for i in range(len(order)):
                    if not dup[i, kept].any():
                        kept.append(i)
            kept = order[kept]; kept = kept[torch.argsort(-area[kept], stable=True)]    # big first, smaller on top
            w = torch.nn.functional.adaptive_avg_pool2d(m[kept].float()[None], 72)[0].flatten(1)
            w = w / w.sum(1, keepdim=True).clamp(min=1e-6)
            s2 = (w @ sam.maps["s2"].float().flatten(1).T).float().cpu().numpy().astype(np.float16)
            km = m[kept].cpu().numpy(); label = np.zeros((S, S), np.uint16)
            for k in range(len(km)):
                label[km[k]] = k + 1
            label[~valid] = 0
        finally:
            sam.clear()
        np.savez_compressed(out / f"frame_{t:06d}.npz", label=label, q=q[kept].float().cpu().numpy(), s2=s2)
        if t % 50 < args.nshards:
            print(f"frame {t}: {len(uv)} prompts, {len(kept)} masks, {np.mean(label > 0):.2f} of pixels covered", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="sam_grid")
    ap.add_argument("--step", type=int, default=16, help="grid spacing (px at the working resolution)")
    ap.add_argument("--min_stab", type=float, default=0.6)
    ap.add_argument("--min_iou", type=float, default=0.7)
    ap.add_argument("--nms", type=float, default=0.8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--frames", type=int, nargs=2, default=None, help="first, last+1 (default: all)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    main(ap.parse_args())
