"""All SAM 3 candidate masks of a run's prompts, as the MPS points they hold (for 3D co-membership, cocluster.py).

Per frame t: the prompts sam_points.py used (sam_points/<src>/frame_t.npz uv), each decoded with its 3 candidates
(sub-part / part / whole); each candidate is kept as the set of the frame's MPS points (da3/mps_points/frame_t.npz) it
covers, with SAM's predicted IoU and stability; candidates holding the same points are one (best score kept).
Writes sam_points/<src>/cands/frame_t.npz: pts (n_cand x n_points packed bits), q, stab, prompt (index into uv),
level (0-2: SAM's candidate slot)."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from sam_points import S, Sam

PERSIST_EGO = Path(__file__).resolve().parents[1]


def main(args):
    run = Path(args.output) / args.name; src = run / "sam_points" / args.src
    out = src / "cands"; out.mkdir(exist_ok=True)
    sam = Sam("cuda")
    n = len(list(src.glob("frame_[0-9]*[0-9].npz")))
    for t in range(args.shard, n, args.nshards):
        z = np.load(src / f"frame_{t:06d}.npz"); pz = np.load(run / f"da3/mps_points/frame_{t}.npz")
        uv, pu, pv = z["uv"], pz["u"].astype(int), pz["v"].astype(int)
        rows, q_, st_, pr_, lv_ = [], [], [], [], []
        if len(uv) and len(pu):
            img = Image.open(run / f"frames/{t:06d}.jpg").convert("RGB")
            ix = ((np.arange(S) + 0.5) * img.size[0] / S).astype(int)
            sam.set(img)
            try:
                for b in range(0, len(uv), args.batch):
                    M, Q, stab = sam.predict(uv[b:b + args.batch] * img.size[0] / S, ix)
                    inside = M[:, :, pv, pu]                   # [n, 3, n_points]
                    for j in range(len(M)):
                        for l in range(3):
                            if inside[j, l].sum() >= 3:
                                rows.append(np.packbits(inside[j, l])); q_.append(Q[j, l]); st_.append(stab[j, l]); pr_.append(b + j); lv_.append(l)
            finally:
                sam.clear()
        if rows:                                           # same points -> one candidate (best predicted IoU)
            R = np.stack(rows); key = {}
            for i in np.argsort(-np.array(q_)):
                key.setdefault(R[i].tobytes(), i)
            k = np.array(sorted(key.values()))
            np.savez_compressed(out / f"frame_{t}.npz", pts=R[k], q=np.array(q_, np.float32)[k], stab=np.array(st_, np.float32)[k],
                                prompt=np.array(pr_, np.int32)[k], level=np.array(lv_, np.int8)[k], n_points=len(pu))
        else:
            np.savez_compressed(out / f"frame_{t}.npz", pts=np.zeros((0, (len(pu) + 7) // 8), np.uint8), q=np.zeros(0, np.float32),
                                stab=np.zeros(0, np.float32), prompt=np.zeros(0, np.int32), level=np.zeros(0, np.int8), n_points=len(pu))
        if t % 50 < args.nshards:
            print(f"frame {t}: {len(uv)} prompts, {len(rows)} candidates, {len(key) if rows else 0} distinct", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="sam_mps")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    main(ap.parse_args())
