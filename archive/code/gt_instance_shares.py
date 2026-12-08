"""Per frame of a run: pixel share of each static GT object instance (ADT instances.json, motion_type static; the
ApartmentEnv shell excluded), at 1/8 resolution. Oracle input of run_da3_online.py --kf_inst.
Writes output/<name>/gt_inst_static.npy (frames x instances, float32).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from eval_sam31 import load_gt_mask
from run_da3_streaming import PERSIST_EGO


def main(args):
    run = Path(args.output) / args.name
    fj = json.load(open(run / "frames/frames.json"))
    seq = Path(args.dataset) / fj["seq"]
    tf = {f["image_path"]: f for f in json.load(open(seq / "transforms.json"))["frames"]}
    inst = json.load(open(seq / "instances.json"))
    keys = [int(k) for k, v in inst.items() if v["motion_type"] == "static" and v["category"] != "shelter"]
    col = {k: i for i, k in enumerate(sorted(keys))}
    H = np.zeros((len(fj["frames"]), len(col)), np.float32)
    for t, f in enumerate(fj["frames"]):
        g = load_gt_mask(seq, tf[f["src_image"]]["segmentation_path"], fj["crop_box"], 8)
        ids, a = np.unique(g, return_counts=True)
        for i, c in zip(ids, a):
            if int(i) in col:
                H[t, col[int(i)]] = c / g.size
    np.save(run / "gt_inst_static.npy", H)
    print(H.shape, "->", run / "gt_inst_static.npy")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--dataset", default=str(PERSIST_EGO / "dataset/adt/processed"))
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    main(ap.parse_args())
