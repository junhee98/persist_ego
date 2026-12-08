"""Hands per frame: SAM 3 concept (text) detection of --prompt ("hand") on the run's frames.
Writes <run>/hands/<tag>/frame_%06d.npz: label (hand instance per pixel at the working resolution, 0 none), score per
instance, hand (union)."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam_points import Sam

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name; out = run / "hands" / args.tag; out.mkdir(parents=True, exist_ok=True)
    n = len(list((run / "frames").glob("*.jpg"))); S = args.size
    sam = Sam("cuda"); proc = sam.proc; proc.set_confidence_threshold(args.thr)
    text = None
    for t in range(n):
        img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")
        iy = ((np.arange(S) + 0.5) * img.size[1] / S).astype(int); ix = ((np.arange(S) + 0.5) * img.size[0] / S).astype(int)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc.set_image(img)
            if text is None:
                text = proc.model.backbone.forward_text([args.prompt], device=proc.device)
            proc.reset_all_prompts(st); st["backbone_out"].update(text); st["geometric_prompt"] = proc.model._get_dummy_prompt()
            o = proc._forward_grounding(st)
            M = (o["masks"].squeeze(1)[:, iy][:, :, ix] > 0.5).cpu().numpy() if len(o["masks"]) else np.zeros((0, S, S), bool)
            q = o["scores"].float().cpu().numpy() if len(o["masks"]) else np.zeros(0, np.float32)
        lab = np.zeros((S, S), np.uint8)
        for k in np.argsort(-M.sum((1, 2))):                     # big first, smaller on top
            lab[M[k]] = k + 1
        np.savez_compressed(out / f"frame_{t:06d}.npz", label=lab, score=q, hand=lab > 0)
        if t % 100 == 0:
            print(f"frame {t}: {len(M)} hands, {np.mean(lab > 0):.3f} of pixels", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="hand")
    ap.add_argument("--prompt", default="hand")
    ap.add_argument("--thr", type=float, default=0.4, help="detection confidence")
    ap.add_argument("--size", type=int, default=504, help="working resolution of the masks")
    main(ap.parse_args())
