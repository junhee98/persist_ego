"""Export merged SAM 3.1 instances (merge_sam31.py) as viewer overlays.

Writes into output/<viewer run>/viewer/sam31/<tag>/ for every --viewer_names run (they must share the SAM run's frames):
  %06d.png       RGBA overlay at the viewer's image size (instance color, alpha 0 where no instance)
  labels.json    {"instances": {id: {"label", "color"}}, "frames": {frame: [[id, cx, cy], ...]}}  (cx, cy in 0..1)
and updates viewer/sam31/index.json (list of tags).
"""

import argparse
import colorsys
import json
from pathlib import Path

import numpy as np
from PIL import Image

PERSIST_EGO = Path(__file__).resolve().parents[1]


def color(i):
    h = (i * 0.61803398875) % 1.0  # golden-ratio hue spacing keeps neighbouring ids distinct
    return [int(255 * c) for c in colorsys.hsv_to_rgb(h, 0.75, 1.0)]


def main(args):
    src = Path(args.output) / args.name / "sam31" / args.tag / "merged"
    meta = json.load(open(src / "tracks.json"))["instances"]
    ids_files = sorted((src / "ids").glob("*.png"))
    lut = np.zeros((max(map(int, meta)) + 1, 4), dtype=np.uint8)
    for i in meta:
        lut[int(i)] = color(int(i)) + [int(255 * args.alpha)]
    instances = {i: {"label": m["label"], "color": "#%02x%02x%02x" % tuple(color(int(i)))} for i, m in meta.items()}

    for vname in args.viewer_names or [args.name]:
        vdir = Path(args.output) / vname / "viewer"
        w, h = json.load(open(vdir / "meta.json"))["image_size"]
        out = vdir / "sam31" / args.tag
        out.mkdir(parents=True, exist_ok=True)
        frames = {}
        for p in ids_files:
            ids = np.array(Image.open(p).resize((w, h), Image.NEAREST))
            Image.fromarray(lut[ids]).save(out / p.name)
            labs = []
            for i in np.unique(ids[ids > 0]):
                v, u = np.nonzero(ids == i)
                if len(v) >= args.min_label_px:
                    labs.append([int(i), round(float(np.median(u)) / w, 4), round(float(np.median(v)) / h, 4)])
            frames[int(p.stem)] = labs
        json.dump({"instances": instances, "frames": frames}, open(out / "labels.json", "w"))
        idx_path = vdir / "sam31" / "index.json"
        tags = sorted(set(json.load(open(idx_path)) if idx_path.exists() else []) | {args.tag})
        json.dump(tags, open(idx_path, "w"))
        print(f"{vname}: {len(ids_files)} overlays -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop", help="SAM 3.1 run dir")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--viewer_names", nargs="*", default=["Apartment_release_decoration_skeleton_seq137_crop",
                                                          "Apartment_release_decoration_skeleton_seq137_crop_gtpose"])
    ap.add_argument("--alpha", type=float, default=0.55)
    ap.add_argument("--min_label_px", type=int, default=150, help="only label instances at least this big (viewer px)")
    main(ap.parse_args())
