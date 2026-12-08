"""Objects people's hands hold or touch, found by a VLM (no motion needed): every --every frames, Qwen3-VL lists the
objects that any person's hands (the camera wearer's own or another person's) hold or touch, each with a general noun,
whose hands ("wearer" / "other", kept for later; not used yet) and a box (it answers boxes on a 0-1000 grid). These are seeds for dyn_text_track.py
(--interact): a detection of the noun matching the box is the object at that frame.
Writes <run>/dyn/<tag>/interactions.json: [{"t", "name", "who", "box": [x0, y0, x1, y1] at the working resolution}].
Runs in the vlm env."""
import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PERSIST_EGO = Path(__file__).resolve().parents[1]
ASK = ("This is a first-person view from a head-mounted camera. List every object that any person's hands are holding or "
       "touching right now: the camera wearer's own hands or the hands of other people in view (not the table or counter "
       "the hands rest on). Answer as a JSON list of {\"name\": a general everyday noun, \"who\": \"wearer\" or \"other\", "
       "\"bbox_2d\": [x1, y1, x2, y2]}; an empty list if no hand touches anything.")
SURFACES = {"table", "counter", "countertop", "desk", "floor", "wall", "kitchen counter", "shelf", "sink", "cabinet", "hand",
            "hands", "arm", "finger", "glove", "person"}


def main(args):
    run = Path(args.output) / args.name; out = run / "dyn" / args.tag; out.mkdir(parents=True, exist_ok=True)
    n = len(list((run / "frames").glob("*.jpg")))
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    found = []
    for t in range(0, n, args.every):
        img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ASK}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            g = model.generate(**inp, max_new_tokens=256, do_sample=False)
        txt = proc.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        try:
            objs = json.loads(re.search(r"\[.*\]", txt, re.S).group(0))
        except Exception:
            objs = []
        for o in objs:
            nm = " ".join(re.findall(r"[a-z]+", str(o.get("name", "")).lower())[:2]); b = o.get("bbox_2d")
            if not nm or nm in SURFACES or not (isinstance(b, list) and len(b) == 4):
                continue
            found.append({"t": t, "name": nm, "who": str(o.get("who", "")), "box": [float(v) * args.size / 1000 for v in b]})
        if t % (args.every * 10) == 0:
            print(f"frame {t}: {[(o['name']) for o in found if o['t'] == t]}", flush=True)
    json.dump(found, open(out / "interactions.json", "w"), indent=1)
    print(f"{len(found)} interactions, names {sorted({o['name'] for o in found})} -> {out / 'interactions.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="objects3")
    ap.add_argument("--every", type=int, default=10, help="ask every this many frames (run frames)")
    ap.add_argument("--size", type=int, default=504, help="working resolution of the masks (boxes are given at it)")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    main(ap.parse_args())
