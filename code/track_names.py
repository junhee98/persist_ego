"""Kind and name of each dynamic track (dyn_track.py output), from a VLM.

Per track --views frames (its larger masks, spread over its life); hand pixels (hands/<hands>) greyed out so a held
object is not answered as the hand. Per view two images (the frame with the track's box in red, the close-up) and the
question: kind (object / own body: the camera wearer's hand, arm or leg seen first-person / other person) and a general
noun. Kind = majority. For an object a last call sees 4 of the close-ups and all the answers and gives its everyday
name, and one more lists other names a detector might know it by: `candidates` (the detector picks among them later).
Writes <run>/dyn/<tag>/names.json: {track id: {"kind", "name", "votes", "frames"}} and names.jpg.
Runs in the `vlm` env (transformers)."""
import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

PERSIST_EGO = Path(__file__).resolve().parents[1]
VIEW = ("The first image is a first-person view (from a head-mounted camera) with one red box drawn on it; the second image "
        "is a close-up of what is inside the red box (grey areas are hidden). What is inside the red box?\n"
        "Answer exactly in the form `kind: noun` where kind is one of\n"
        "  object - a thing (furniture, container, tool, food, decoration, ...)\n"
        "  own-body - the camera wearer's own hand, arm, leg or foot, seen from their own viewpoint\n"
        "  other-person - another person or part of another person\n"
        "and noun is one or two lowercase English words naming its general category (for example `mug`, not `black ceramic mug`).")
FINAL = ("These images are close-ups of one and the same object, seen at different moments. Answers given for them were: {}.\n"
         "Give its everyday name: the common noun people use for this kind of object, without colour or material, but "
         "specific enough to tell it from other things in a room (for example `picture frame`, not `frame`; `spoon`, not "
         "`wood`; `mug`, not `container`). One or two lowercase English words, the noun only.")
ALT = ("These images are close-ups of one and the same object. List up to four different common names (one or two lowercase "
       "English words each) an object detector might know this kind of object by, most likely first, separated by commas. "
       "Answer with the names only.")
KINDS = ("object", "own-body", "other-person")


def ask(proc, model, images, text, max_new=16):
    msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                                   enable_thinking=False).to("cuda")
    with torch.inference_mode():
        gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return proc.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()


def main(args):
    run = Path(args.output) / args.name; d = run / "dyn" / args.tag; hd = run / "hands" / args.hands
    tracks = json.load(open(d / "tracks.json"))["tracks"]
    n = len(list(d.glob("frame_*.npz")))
    area = collections.defaultdict(dict)                    # track -> frame -> (mask area, bbox) at the working resolution
    for t in range(n):
        L = np.load(d / f"frame_{t:06d}.npz")["label"]
        for i in np.unique(L[L > 0]):
            ys, xs = np.nonzero(L == i); area[int(i)][t] = (len(xs), (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    S = L.shape[0]
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    names, sheet = {}, []
    for tr in tracks:
        a = area[tr["id"]]
        big = sorted(t for t in a if a[t][0] >= np.median([v[0] for v in a.values()]))
        views = list(dict.fromkeys(big[int(q * (len(big) - 1))] for q in np.linspace(0.05, 0.95, args.views))) if big else []
        kinds, nouns, crops = [], [], []
        for t in views:
            img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB"); sc = img.size[0] / S
            if hd.exists():                                 # hands greyed out
                h = np.array(Image.fromarray(np.load(hd / f"frame_{t:06d}.npz")["hand"].astype(np.uint8) * 255).resize(img.size)) > 127
                arr = np.array(img); arr[h] = 128; img = Image.fromarray(arr)
            x0, y0, x1, y1 = [v * sc for v in a[t][1]]; w, h_ = x1 - x0, y1 - y0
            box = img.copy(); ImageDraw.Draw(box).rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=max(3, int(img.size[0] / 200)))
            m = 0.25; crop = img.crop((max(0, x0 - m * w), max(0, y0 - m * h_), min(img.size[0], x1 + m * w), min(img.size[1], y1 + m * h_)))
            txt = ask(proc, model, [box, crop], VIEW)
            k = next((k for k in KINDS if k in txt), "object"); nn = " ".join(re.findall(r"[a-z]+", txt.split(":")[-1])[:2])
            kinds.append(k); nouns.append(nn); crops.append(crop); sheet.append((tr["id"], t, crop.resize((140, 140)), f"{k[:5]}: {nn}"))
        kind = collections.Counter(kinds).most_common(1)[0][0] if kinds else "object"
        name = collections.Counter(nouns).most_common(1)[0][0] if nouns else ""
        if kind == "object" and crops:                       # the most general common noun over all the views
            pick = [crops[int(q * (len(crops) - 1))] for q in np.linspace(0, 1, min(4, len(crops)))]
            ans = ask(proc, model, pick, FINAL.format(", ".join(f"`{x}`" for x in nouns)), 8)
            name = " ".join(re.findall(r"[a-z]+", ans)[:2]) or name
            alts = [" ".join(re.findall(r"[a-z]+", x)[:2]) for x in ask(proc, model, pick, ALT, 30).split(",")]
        else:
            alts = []
        cands = list(dict.fromkeys(x for x in [name] + alts + [x for x, _ in collections.Counter(nouns).most_common()]
                                   if x and x not in ("own body", "other person")))
        names[tr["id"]] = {"kind": kind, "name": name, "candidates": cands, "votes": [f"{k}: {x}" for k, x in zip(kinds, nouns)], "frames": views}
        print(f"track {tr['id']}: {kind} / {name}   {collections.Counter(kinds)}  candidates {cands}", flush=True)
    json.dump(names, open(d / "names.json", "w"), indent=1)
    rows = collections.defaultdict(list)
    for i, t, c, nm in sheet:
        rows[i].append((t, c, nm))
    W = 140 * args.views + 230; img = Image.new("RGB", (W, 155 * max(len(rows), 1)), (20, 20, 20)); dr = ImageDraw.Draw(img)
    for r, (i, vs) in enumerate(rows.items()):
        dr.text((6, 155 * r + 60), f"track {i}\n{names[i]['kind']}\n-> {names[i]['name']}", fill=(255, 255, 0))
        for c, (t, cr, nm) in enumerate(vs):
            img.paste(cr, (230 + 140 * c, 155 * r + 12)); dr.text((232 + 140 * c, 155 * r), f"t{t} {nm}", fill=(255, 255, 255))
    img.save(d / "names.jpg")
    print(f"{len(names)} tracks -> {d / 'names.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="trackhand")
    ap.add_argument("--hands", default="hand")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--views", type=int, default=8)
    main(ap.parse_args())
