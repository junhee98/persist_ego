"""Dense DINOv3 patch features for the DA3 input frames, reduced with one fixed PCA.

Runs in the `vlm` env (needs transformers >= 4.56). Every frame (frames/%06d.jpg, the cropped square DA3 sees) is
resized to --size and passed through DINOv3; the patch tokens (size/16 per side) are L2-normalised and projected with
a PCA fitted once on tokens sampled from every --pca_every-th frame, so the basis never changes while frames stream in.

Writes output/<name>/feat3d/<tag>/feats.npy  float16 [n_frames, g, g, dim] (L2-normalised after projection)
                                   pca.npz    mean, components, explained variance
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

PERSIST_EGO = Path(__file__).resolve().parents[1]
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


@torch.no_grad()
def patch_tokens(model, path, size):
    im = np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC), np.float32) / 255
    x = torch.from_numpy((im - MEAN) / STD).permute(2, 0, 1)[None].cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(pixel_values=x).last_hidden_state[0]
    g = size // model.config.patch_size
    tok = h[1 + model.config.num_register_tokens:].float()          # drop CLS + register tokens
    return torch.nn.functional.normalize(tok, dim=-1).reshape(g, g, -1)


def main(args):
    run = Path(args.output) / args.name
    out = run / "feat3d" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    frames = sorted((run / "frames").glob("*.jpg"))
    model = AutoModel.from_pretrained(args.model).cuda().eval()

    # 1. fixed PCA basis from tokens of a frame subset
    rng = np.random.default_rng(0)
    sample = []
    for p in frames[::args.pca_every]:
        t = patch_tokens(model, p, args.size).reshape(-1, model.config.hidden_size).cpu().numpy()
        sample.append(t[rng.choice(len(t), min(len(t), 1024), replace=False)])
    sample = np.concatenate(sample)
    mean = sample.mean(0)
    _, sv, vt = np.linalg.svd(sample - mean, full_matrices=False)
    comps = vt[:args.dim].astype(np.float32)
    var = sv ** 2 / (sv ** 2).sum()
    np.savez(out / "pca.npz", mean=mean, components=comps, explained=var[:args.dim])
    print(f"PCA on {len(sample)} tokens: {args.dim} dims keep {var[:args.dim].sum() * 100:.1f}% of the variance")

    # 2. project every frame
    g = args.size // model.config.patch_size
    feats = np.lib.format.open_memmap(out / "feats.npy", mode="w+", dtype=np.float16, shape=(len(frames), g, g, args.dim))
    mean_t, comps_t = torch.from_numpy(mean).cuda(), torch.from_numpy(comps).cuda()
    for i, p in enumerate(frames):
        f = (patch_tokens(model, p, args.size) - mean_t) @ comps_t.T
        feats[i] = torch.nn.functional.normalize(f, dim=-1).cpu().numpy().astype(np.float16)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(frames)}", flush=True)
    feats.flush()
    json.dump({"model": args.model, "size": args.size, "grid": g, "dim": args.dim, "n_frames": len(frames),
               "pca_kept": float(var[:args.dim].sum())}, open(out / "meta.json", "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="dinov3_vitl16")
    ap.add_argument("--model", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    ap.add_argument("--size", type=int, default=1024, help="input resolution (multiple of 16)")
    ap.add_argument("--dim", type=int, default=64, help="PCA dimensions kept")
    ap.add_argument("--pca_every", type=int, default=10, help="fit the PCA on every n-th frame")
    main(ap.parse_args())
