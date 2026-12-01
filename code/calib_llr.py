"""Per-cue log-likelihood ratios for assoc_match.py --llr, from one GT-labelled run (assoc_match.py --dump).

A scored pair (mask, object) is 'same' when the mask's GT object is the object's GT object (the majority GT of the
masks it was given); pairs with unknown GT, or GT that is not one object (--instances categories shelter = the
whole apartment shell, person) are left out. Each cue (geo: Method A score, app: appearance cosine,
loc: distance / location scale) gets llr(x) = log p(x | same) - log p(x | other) from smoothed histograms (naive
Bayes: cues treated as independent), clipped to +-(--clip) and made monotone (non-decreasing in geo and app, non-increasing
in loc: far candidates are only scored when they look alike, which would otherwise make distance look like evidence). Writes a json {cue: {x: bin centres, llr: values}}.
"""

import argparse
import collections
import json

import numpy as np


def main(args):
    z = np.load(args.dump)
    P, A = z["pairs"], z["assigned"]
    per = collections.defaultdict(collections.Counter)
    inst = json.load(open(args.instances))
    good = {int(k) for k, v in inst.items() if v["category"] not in ("shelter", "person")}
    for o, g in A[:, :2]:
        if g in good:
            per[o][g] += 1
    maj = {o: c.most_common(1)[0][0] for o, c in per.items()}
    og = np.array([maj.get(int(o), -1) for o in P[:, 2]])
    mg = P[:, 1].astype(np.int64)
    bad = np.array([int(k) for k, v in inst.items() if v["category"] in ("shelter", "person")])
    mg[np.isin(mg, bad)] = -1; og[np.isin(og, bad)] = -1
    ok = (mg >= 0) & (og >= 0)
    same = (mg == og)[ok]
    out = {}
    for k, col, lo, hi in (("geo", 3, 0.0, 1.0), ("app", 4, -0.2, 1.0), ("loc", 5, 0.0, 6.0)):
        x = P[ok, col].clip(lo, hi)
        edges = np.linspace(lo, hi, args.bins + 1)
        hs, _ = np.histogram(x[same], edges); hd, _ = np.histogram(x[~same], edges)
        ps = (hs + args.alpha) / (hs.sum() + args.alpha * args.bins)
        pd = (hd + args.alpha) / (hd.sum() + args.alpha * args.bins)
        l = np.clip(np.log(ps) - np.log(pd), -args.clip, args.clip)
        l = np.minimum.accumulate(l) if k == "loc" else np.maximum.accumulate(l)
        out[k] = {"x": ((edges[:-1] + edges[1:]) / 2).round(4).tolist(), "llr": l.round(3).tolist()}
        print(k, "same", int(same.sum()), "other", int((~same).sum()), "llr:", " ".join(f"{a:.2f}:{b:+.1f}" for a, b in zip(out[k]["x"][::2], out[k]["llr"][::2])))
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--instances", required=True, help="the sequence's instances.json")
    ap.add_argument("--clip", type=float, default=6.0)
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=1.0, help="histogram smoothing (counts per bin)")
    main(ap.parse_args())
