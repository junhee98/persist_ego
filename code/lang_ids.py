"""Language features per scene id (language A): every id of the scene video (merge_scene.py; static linker ids and
dynamic objects, people / own body excluded) gets one SigLIP2 image embedding, the normalized mean over its --views
largest clean sightings (whole in the frame, no hand / person touching it; then the largest others; time-spread: at
most one per --gap frames) of the object's crop (--crop masked: background grey, as
tracklet_embed.py; context: its box enlarged --context times, the image as is). A 3D Gaussian carries an id (gs_joint.py), so the embedding is looked up, not distilled.
Also embeds text prompts ("a photo of a <name>") for --texts or, on ADT, the categories of the sequence's instances.
Writes output/<run>/scene/<tag>/lang_<model short name>.npz: ids, emb, texts, text_emb. Runs in the vlm env."""
import argparse, json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from tracklet_embed import masked_crop

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name; sd = run / "scene" / args.scene
    info = {int(k): v for k, v in json.load(open(sd / "scene.json"))["ids"].items()}
    keep = {i for i, v in info.items() if v.get("kind", "static") not in ("person", "own_body")}
    n = len(list((sd / "ids").glob("*.png"))); area = {}
    body = np.array([i for i, v in info.items() if v.get("kind") in ("person", "own_body")])
    def grow(m, r=3):                                       # binary dilation by r px (square), numpy only
        p = np.pad(m, r); return np.lib.stride_tricks.sliding_window_view(p, (2 * r + 1, 2 * r + 1)).any((-1, -2))
    for t in range(0, n, 2):
        a = np.array(Image.open(sd / f"ids/{t:06d}.png")); near_body = grow(np.isin(a, body))
        u, c = np.unique(a[a > 0], return_counts=True)
        for i, k in zip(u.tolist(), c.tolist()):
            if i in keep and k >= args.min_px:
                m = a == i; ys, xs = np.nonzero(m)
                clean = not (ys.min() == 0 or xs.min() == 0 or ys.max() == a.shape[0] - 1 or xs.max() == a.shape[1] - 1 or (m & near_body).any())
                area.setdefault(i, []).append((clean, k, t))   # clean: whole in the frame, no hand / person on it
    model = AutoModel.from_pretrained(args.model, dtype=torch.float16).cuda().eval(); proc = AutoProcessor.from_pretrained(args.model)
    ids, emb = [], []
    with torch.no_grad():
        for i, obs in sorted(area.items()):
            pick = []
            for clean, k, t in sorted(obs, reverse=True):     # clean views first, then the largest
                if all(abs(t - u) >= args.gap for u in pick):
                    pick.append(t)
                if len(pick) >= args.views:
                    break
            crops = []
            for t in pick:
                m = np.array(Image.open(sd / f"ids/{t:06d}.png")) == i
                img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")
                if args.crop == "masked":
                    crops.append(masked_crop(img, m, m.shape[0])[0])
                else:                                       # context: the object's box enlarged by --context, image as is
                    sc_ = img.size[0] / m.shape[0]; ys, xs = np.nonzero(m); cx, cy = (xs.min() + xs.max() + 1) / 2 * sc_, (ys.min() + ys.max() + 1) / 2 * sc_
                    side = max(xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()) * sc_ * args.context
                    crops.append(img.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))))
            x = proc(images=crops, return_tensors="pt")["pixel_values"].cuda().half()
            f = model.get_image_features(pixel_values=x); f = (f.pooler_output if hasattr(f, 'pooler_output') else f).float(); f = f / f.norm(dim=-1, keepdim=True)
            m_ = f.mean(0); ids.append(i); emb.append((m_ / m_.norm()).cpu().numpy())
        texts = args.texts
        if not texts:
            fj = json.load(open(run / "frames/frames.json")); seq = next((PERSIST_EGO / "dataset").glob(f"*/processed/{fj['seq']}"))
            texts = sorted({v["category"] for v in json.load(open(seq / "instances.json")).values()}) if (seq / "instances.json").exists() else []
        te = np.zeros((0, len(emb[0])), np.float32)
        if texts:
            tok = proc(text=[f"a photo of a {t}." for t in texts], padding="max_length", max_length=64, return_tensors="pt").to("cuda")
            tf = model.get_text_features(**tok); tf = (tf.pooler_output if hasattr(tf, 'pooler_output') else tf).float(); te = (tf / tf.norm(dim=-1, keepdim=True)).cpu().numpy()
    out = sd / f"lang_{args.model.split('/')[-1]}{'' if args.crop == 'masked' else '_ctx'}.npz"
    np.savez_compressed(out, ids=np.array(ids), emb=np.stack(emb).astype(np.float32), texts=np.array(texts), text_emb=te.astype(np.float32),
                        logit_scale=float(model.logit_scale.exp()), logit_bias=float(model.logit_bias))   # SigLIP's pair probability
    print(f"{len(ids)} ids, {len(texts)} texts -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--scene", default="scene")
    ap.add_argument("--model", default="google/siglip2-so400m-patch14-384")
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--gap", type=int, default=20, help="frames between the views of one id")
    ap.add_argument("--min_px", type=int, default=400, help="id pixels (working resolution) for a view")
    ap.add_argument("--texts", nargs="*", default=None)
    ap.add_argument("--crop", choices=["masked", "context"], default="masked", help="masked: background grey; context: the box enlarged, image as is")
    ap.add_argument("--context", type=float, default=1.5)
    main(ap.parse_args())
