"""DINOv3 appearance of masks (dyn_text_track.py: masks.npz of the tracklet detections "label|t|k", fill_masks.npz of the
gap candidates "group|t"): the mask-mean of the ViT-L patch features of the masked crop (background grey).
DINOv3 mask-mean was the re-id feature that best told one object from another of the same name (AUC .94 / .95 on
seq137 / seq136, vs .82 / .94 for the SAM tracker feature and .80 / .85 for SigLIP2).
Writes dyn/<tag>/<out> with the same keys. Runs in the vlm env."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

PERSIST_EGO = Path(__file__).resolve().parents[1]


def masked_crop(img, m, S):
    sc = img.size[0] / S; ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = xs.min() * sc, ys.min() * sc, (xs.max() + 1) * sc, (ys.max() + 1) * sc
    side = max(x1 - x0, y1 - y0) * 1.15; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
    mk = Image.fromarray(m.astype(np.uint8) * 255).resize(img.size, Image.NEAREST)
    a = np.array(img); a[np.array(mk) == 0] = 128
    return Image.fromarray(a).crop(box), mk.crop(box)


def frame_of(key):
    p = key.split("|")
    return int(p[1]) if len(p) == 2 else int(p[-2])


def main(args):
    run = Path(args.output) / args.name; d = run / "dyn" / args.tag
    M = np.load(d / args.masks)
    model = AutoModel.from_pretrained(args.model, dtype=torch.float32).cuda().eval(); proc = AutoImageProcessor.from_pretrained(args.model)
    out = {}
    for key in sorted(M.files, key=frame_of):
        t = frame_of(key); pk = M[key]; S = int(np.sqrt(len(pk) * 8))
        m = np.unpackbits(pk)[:S * S].reshape(S, S).astype(bool)
        c, mk = masked_crop(Image.open(run / f"frames/{t:06d}.jpg").convert("RGB"), m, S)
        with torch.inference_mode():
            h = model(**{a: b.cuda() for a, b in proc(c, return_tensors="pt").items()}).last_hidden_state[0]
        g = int(np.sqrt(h.shape[0] - 1 - model.config.num_register_tokens)); pt = h[-g * g:]
        w = torch.from_numpy(np.array(mk.resize((g, g), Image.BILINEAR), np.float32) / 255).cuda().flatten()
        f = ((pt * w[:, None]).sum(0) / w.sum().clamp(min=1e-6)).cpu().numpy()
        out[key] = (f / np.linalg.norm(f)).astype(np.float16)
    np.savez(d / args.out, **out)
    print(f"{len(out)} masks -> {d / args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="objects")
    ap.add_argument("--masks", default="masks.npz")
    ap.add_argument("--out", default="emb.npz")
    ap.add_argument("--model", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    main(ap.parse_args())
