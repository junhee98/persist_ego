"""Scene describer: a Qwen VLM lists the kinds of things visible in a frame as short nouns (SAM 3 text prompts).

Every --every-th frame (causal: frame t's call sees frame t only). Thinking off, greedy, repetition penalty (without the
"each kind once" instruction and the penalty the model listed one noun per instance until the token limit). Output nouns:
lower case, deduplicated; phrases longer than --max_words are dropped (the model sometimes copies the instruction's
example phrases). People are left out (the wearer's body is not a scene object). Run in the `vlm` env.
Writes <run>/describer/<tag>.json: {frame: [nouns], "_time": [s per call], "_model", "_prompt"}.
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PERSIST_EGO = Path(__file__).resolve().parents[1]
PROMPT = ("List every kind of thing visible in this image that can be segmented as its own region: furniture, appliances, "
          "doors, windows, pictures on walls, decorations, small items on tables or shelves, and also the wall, floor and "
          "ceiling. Do not include people or body parts. Use short common English nouns (one or two words), singular, "
          "without colours or other adjectives. Name whole objects, not their parts. Name each kind of thing once, even if "
          "there are several of it. Answer with a JSON array of strings only.")


def main(args):
    run = Path(args.output) / args.name
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    n = len(list((run / "frames").glob("*.jpg")))
    out, times = {}, []
    for t in range(0, n, args.every):
        img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                                       enable_thinking=False).to("cuda")
        torch.cuda.synchronize(); t0 = time.time()
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=300, do_sample=False, repetition_penalty=1.05)
        torch.cuda.synchronize(); times.append(time.time() - t0)
        txt = proc.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        nouns = {re.sub(r"\s+", " ", x.strip().lower()) for x in re.findall(r'"([^"]+)"', txt)}   # also a cut-off array
        out[t] = sorted(x for x in nouns if x and len(x.split()) <= args.max_words)
        if t % 100 == 0:
            print(t, f"{times[-1]:.2f}s", out[t], flush=True)
    out.update(_time=times, _model=args.model, _prompt=PROMPT)
    (run / "describer").mkdir(exist_ok=True)
    json.dump(out, open(run / "describer" / f"{args.tag}.json", "w"), indent=0)
    print(f"{len(times)} calls, {sum(times) / len(times):.2f} s/call, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_mv")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--tag", default="qwen35_9b")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--max_words", type=int, default=2)
    main(ap.parse_args())
