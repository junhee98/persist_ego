"""Our instances as EgoLifter's 2D segmentation input (third_party/egolifter, model=persist): per frame
<processed seq>/<folder>/images/rgb_<ts>.pkl.gz = {"mask": [], "label": int16 (1408, 1408), upright like GSA results}
with label = the linker's global id (>= 1), -1 none, -2 left out of the static scene (the masks of the ids the linker saw
move and people / hands, dilated --dilate px), the same pixels gs_refine.py leaves out."""

import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name
    fj = json.load(open(run / "frames/frames.json")); W = fj["K"]["w"]
    out = PERSIST_EGO / "dataset/adt/processed" / fj["seq"] / args.folder / "images"; out.mkdir(parents=True, exist_ok=True)
    moved = json.load(open(run / f"sam31/{args.tag}/merged/tracks.json"))["moved_ids"]
    people = np.unpackbits(np.load(run / "ignore/people.npz")["masks"], axis=-1)
    for t, f in enumerate(fj["frames"]):
        ids = np.array(Image.open(run / f"sam31/{args.tag}/merged/ids/{t:06d}.png")).astype(np.int16)
        pp = np.array(Image.fromarray(people[t, :, :people.shape[1]].astype(np.uint8)).resize((W, W), Image.NEAREST)) > 0
        left = ndimage.binary_dilation(np.isin(ids, moved) | pp, iterations=args.dilate)
        label = np.where(ids > 0, ids, -1).astype(np.int16); label[left] = -2
        with gzip.open(out / (Path(f["src_image"]).stem + ".pkl.gz"), "wb") as fh:
            pickle.dump({"mask": [], "label": label}, fh)
    print(f"{len(fj['frames'])} frames -> {out}; ids up to {max(int(np.array(Image.open(p)).max()) for p in sorted((run / f'sam31/{args.tag}/merged/ids').glob('*.png'))[::50])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run (frames at the processed size, sam31/<tag>, ignore/people.npz)")
    ap.add_argument("--tag", default="lean7_final")
    ap.add_argument("--folder", default="persist_lean7", help="folder in the processed sequence (EgoLifter lift.det_folder_name)")
    ap.add_argument("--dilate", type=int, default=6)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    main(ap.parse_args())
