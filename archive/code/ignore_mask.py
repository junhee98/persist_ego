"""Per-frame ignore region (people: person, hand) from SAM 3 concept (text) detection.

Writes output/<name>/ignore/<tag>.npz: masks (frames x 504 x 504 bool, packed along the last axis).
ponytail: separate pass (one more image encoding per frame); fold into sam_points.py if its time matters.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam_points import Sam, S

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name
    nouns = [x for x in args.nouns.split(",") if x]
    sam = Sam("cuda"); proc = sam.proc; proc.set_confidence_threshold(args.thr)
    n = len(list((run / "frames").glob("*.jpg")))
    out = np.zeros((n, S, S // 8), np.uint8)
    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        text = {p: proc.model.backbone.forward_text([p], device=proc.device) for p in nouns}
        for t in range(n):
            img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")
            iy = ((np.arange(S) + 0.5) * img.size[1] / S).astype(int); ix = ((np.arange(S) + 0.5) * img.size[0] / S).astype(int)
            st = proc.set_image(img); ign = np.zeros((S, S), bool)
            for p in nouns:
                proc.reset_all_prompts(st); st["backbone_out"].update(text[p]); st["geometric_prompt"] = proc.model._get_dummy_prompt()
                o = proc._forward_grounding(st)
                if len(o["masks"]):
                    ign |= (o["masks"].squeeze(1)[:, iy][:, :, ix] > 0.5).any(0).cpu().numpy()
            out[t] = np.packbits(ign, axis=-1)
            if t % 100 == 0:
                print(f"frame {t}/{n}: {ign.mean():.3f} ignored, {(time.time() - t0) / (t + 1):.2f} s/frame", flush=True)
    (run / "ignore").mkdir(exist_ok=True)
    np.savez_compressed(run / "ignore" / f"{args.tag}.npz", masks=out)
    print(f"done {(time.time() - t0) / n:.2f} s/frame -> {run / 'ignore' / args.tag}.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="people")
    ap.add_argument("--nouns", default="person,hand")
    ap.add_argument("--thr", type=float, default=0.3)
    main(ap.parse_args())
