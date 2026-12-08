"""EgoLifter's 2D segmentation input (scripts/generate_gsa_results.py --class_set none --sam_variant sam) for the frames
of one of our runs: the processed image resized to 512 px (longer side), turned upright, SAM ViT-H automatic masks with
the default arguments, masks whose box covers >= 60 % of the image dropped; written as
<processed seq>/gsa_det_none_sam/images/<image>.pkl.gz ({"mask", "xyxy", "confidence"}). Runs in the egolifter env.
usage: gen_gsa_none.py <run> [--ckpt sam_vit_h_4b8939.pth]"""
import argparse, gzip, json, pickle
from pathlib import Path

import numpy as np
from PIL import Image

PE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--ckpt", default=str(PE.parent / "third_party/checkpoints/sam_vit_h_4b8939.pth"))
args = ap.parse_args()
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
fj = json.load(open(PE / "output" / args.run / "frames/frames.json")); seq = next((PE / "dataset").glob(f"*/processed/{fj['seq']}"))
out = seq / "gsa_det_none_sam/images"; out.mkdir(parents=True, exist_ok=True)
gen = SamAutomaticMaskGenerator(sam_model_registry["vit_h"](checkpoint=args.ckpt).cuda())
for k, fr in enumerate(fj["frames"]):
    f = out / f"{Path(fr['src_image']).stem}.pkl.gz"
    if f.exists():
        continue
    im = Image.open(seq / fr["src_image"]).convert("RGB"); s = 512 / max(im.size)
    img = np.array(im.resize((int(im.size[0] * s), int(im.size[1] * s))).rotate(-90, expand=True))
    res = gen.generate(img)
    xyxy = np.array([[r["bbox"][0], r["bbox"][1], r["bbox"][0] + r["bbox"][2], r["bbox"][1] + r["bbox"][3]] for r in res], np.float32).reshape(-1, 4)
    keep = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) / (img.shape[0] * img.shape[1]) < 0.6
    det = {"image_path": str(seq / fr["src_image"]), "mask": np.array([r["segmentation"] for r in res], bool).reshape(-1, *img.shape[:2])[keep],
           "xyxy": xyxy[keep], "confidence": np.array([r["predicted_iou"] for r in res], np.float32)[keep]}
    pickle.dump(det, gzip.open(f, "wb"))
    if k % 50 == 0:
        print(f"frame {k}/{len(fj['frames'])}: {keep.sum()} masks", flush=True)
print(f"-> {out}")
