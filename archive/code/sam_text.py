"""Per-frame SAM 3 masks from the scene describer's nouns (describe_scene.py): SAM 3 concept (text) detection.

Per frame t:
  1 nouns     the describer's nouns of its last --keep calls at frames <= t, plus --base
  2 detect    one image encoding, one grounding pass per noun (text features cached); detections with score >= --thr
  3 merge     detections across nouns: mask NMS (IoU >= --nms, higher score kept); each kept mask also collects the scores
              of the dropped detections it suppressed (its per-noun scores, e.g. cabinet 0.8 / shelf 0.5)
  4 ignore    masks of the --ignore nouns (person, hand) are not kept; their pixels are the frame's ignore region
  5 label map kept masks painted big first, smaller on top; the ignore region is cleared
Writes output/<name>/sam_text/<tag>/frame_%06d.npz: label (504 x 504, 0 = none), ignore, and per label k (1..): noun,
score; det_label / det_noun / det_score (all detections merged into label k).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam_points import Sam, S

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name
    desc = json.load(open(run / "describer" / f"{args.desc}.json"))
    calls = sorted(int(k) for k in desc if not k.startswith("_"))
    base, ign_n = [b for b in args.base.split(",") if b], [x for x in args.ignore.split(",") if x]
    out = run / "sam_text" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    sam = Sam("cuda"); proc = sam.proc; proc.set_confidence_threshold(args.thr)
    text = {}
    n = len(list((run / "frames").glob("*.jpg")))
    t0, done = time.time(), 0
    for t in range(args.shard, n, args.nshards):
        ks = [k for k in calls if k <= t][-args.keep:]
        nouns = sorted(set(base).union(*[desc[str(k)] for k in ks]) - set(ign_n)) + ign_n
        img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")
        iy = ((np.arange(S) + 0.5) * img.size[1] / S).astype(int); ix = ((np.arange(S) + 0.5) * img.size[0] / S).astype(int)
        M, Q, N = [], [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc.set_image(img)
            for p in nouns:
                if p not in text:
                    text[p] = proc.model.backbone.forward_text([p], device=proc.device)
                proc.reset_all_prompts(st); st["backbone_out"].update(text[p]); st["geometric_prompt"] = proc.model._get_dummy_prompt()
                o = proc._forward_grounding(st)
                if len(o["masks"]):
                    M.append((o["masks"].squeeze(1)[:, iy][:, :, ix] > 0.5).cpu().numpy())
                    Q.append(o["scores"].float().cpu().numpy()); N += [p] * len(o["masks"])
        lab = np.zeros((S, S), np.uint16); ign = np.zeros((S, S), bool)
        names, scores, det = [], [], []
        if M:
            M, Q, N = np.concatenate(M), np.concatenate(Q), np.array(N)
            isig = np.isin(N, ign_n)
            if isig.any():
                ign = M[isig].any(0)
            M, Q, N = M[~isig], Q[~isig], N[~isig]
        if len(M):
            order = np.argsort(-Q)
            sm = M[order][:, ::4, ::4].reshape(len(M), -1).astype(np.float32)
            inter = sm @ sm.T; ar = sm.sum(1)
            iou = inter / np.maximum(ar[:, None] + ar[None] - inter, 1)
            kept, owner = [], np.full(len(M), -1)
            for i in range(len(order)):
                if not M[order[i]].any():
                    continue
                dup = [j for j in kept if iou[i, j] >= args.nms]
                if dup:
                    owner[order[i]] = order[dup[0]]
                else:
                    kept.append(i); owner[order[i]] = order[i]
            kept = order[kept]
            for k, i in enumerate(sorted(kept, key=lambda i: -M[i].sum()), 1):
                lab[M[i]] = k; names.append(N[i]); scores.append(Q[i])
                det += [(k, N[j], Q[j]) for j in np.flatnonzero(owner == i)]
            lab[ign] = 0
        np.savez_compressed(out / f"frame_{t:06d}.npz", label=lab, ignore=ign, noun=np.array(names), score=np.array(scores, np.float32),
                            det_label=np.array([d[0] for d in det], np.int32), det_noun=np.array([d[1] for d in det]),
                            det_score=np.array([d[2] for d in det], np.float32))
        done += 1
        if t % 100 < args.nshards:
            print(f"frame {t}: {len(nouns)} nouns, {lab.max()} masks, {(time.time() - t0) / done:.2f} s/frame", flush=True)
    print(f"done {(time.time() - t0) / done:.2f} s/frame -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_mv")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--desc", default="qwen35_9b", help="describer/<desc>.json")
    ap.add_argument("--tag", default="desc_qwen35_9b")
    ap.add_argument("--keep", type=int, default=2, help="describer calls whose nouns are used")
    ap.add_argument("--base", default="furniture,decoration,appliance,box,book", help="nouns always used")
    ap.add_argument("--ignore", default="person,hand", help="nouns whose masks are left out")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--nms", type=float, default=0.8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    main(ap.parse_args())
