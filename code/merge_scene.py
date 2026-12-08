"""One id video for the whole scene: the static linker's ids (sam31/<static>/merged/ids, assoc_rule4d.py) with the
dynamic objects, people and the wearer's own body (dyn/<dyn>, dyn_text_track.py) on top.

Kinds (each id has one):
  static          a linker id that is not a dynamic object's
  own_body        the wearer's hands / arms: hand blobs (hand_mask.py hands, own-body tracks) within arm's reach of the
                  camera (depth < --reach_arm) that touch no other person
  person          another person (dyn_text_track.py --persons: >= 0.7 m away, >= 10 frames) with the hand blobs that touch
                  its mask in 2D and depth (a far hand touching no person: an unidentified person, id 20000)
  wearer_object   a dynamic object the wearer moved: in the frames it moves (mostly dynamic pixels), its mask touches the
                  wearer's hands (in 2D and in depth: within --touch_m) more often than another person; the VLM's
                  interactions (whose hands held it) count as contacts too
  other_object    a dynamic object another person moved (the same evidence, for a third person's hands / body)
  moved_unseen    a dynamic object with motion evidence but no contact seen (moved out of view, or a place seen empty)
A linker id is a dynamic object's when most of its pixels (>= --own_share over its frames) lie on that object's masks:
it then takes the object's id everywhere (also where the dynamic mask missed the object).
Ids: static = the linker's, dynamic objects 10000 + id, people 20000 + id, own body 30000. Paint order: static,
objects, people, own body.
Writes output/<run>/scene/<tag>/ids/<t>.png (uint16, working resolution) and scene.json."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

PERSIST_EGO = Path(__file__).resolve().parents[1]
OWN = 30000


def bodies(L, hand, D, people, args):
    """The wearer's hands vs other people's. Person masks are other people (the wearer's own arms are no person tracklet,
    dyn_text_track.py). A hand blob touching a person's mask in 2D and in depth (median depths within --touch_m) is that
    person's; else a hand within arm's reach (median depth < --reach_arm) is the wearer's; else an unidentified person
    (20000). Returns (own mask, label map of other people's pixels, -1 = unidentified)."""
    oth = np.where(np.isin(L, list(people)), L, 0); own = np.zeros_like(hand)
    lab, k = ndimage.label(hand & (D > 0))
    for j in range(1, k + 1):
        c = lab == j; band = ndimage.binary_dilation(c, iterations=args.touch) & (oth > 0)
        dc = np.median(D[c])
        if band.sum() >= 5 and abs(np.median(D[band]) - dc) < args.touch_m:
            oth[c] = np.bincount(oth[band]).argmax()
        elif dc < args.reach_arm:
            own |= c
        else:
            oth[c] = -1
    return own, oth


def main(args):
    run = Path(args.output) / args.name; dd = run / "dyn" / args.dyn; out = run / "scene" / args.tag
    (out / "ids").mkdir(parents=True, exist_ok=True)
    T = json.load(open(dd / "tracks.json")); n = len(list(dd.glob("frame_*.npz")))
    inter = json.load(open(dd / "interactions.json")) if (dd / "interactions.json").exists() else []
    objs = {o["id"]: o for o in T["objects"]}
    people = {i for i, o in objs.items() if o["name"] == "person"}
    load_static = lambda t, S: np.array(Image.open(run / f"sam31/{args.static}/merged/ids/{t:06d}.png").resize((S, S), Image.NEAREST)).astype(np.int64)
    # pass 1: static id -> dynamic object overlaps; contacts of each object with own hands / other people
    ov, tot = collections.Counter(), collections.Counter()
    contact = collections.defaultdict(lambda: [0, 0])                 # object -> [own hand frames, other person frames]
    for t in range(n):
        z = np.load(dd / f"frame_{t:06d}.npz"); L = z["label"].astype(np.int64); S = L.shape[0]
        St = load_static(t, S)
        for s, c in zip(*np.unique(St[St > 0], return_counts=True)):
            tot[s] += c
        m = (St > 0) & (L > 0) & ~np.isin(L, list(people))
        for (s, d), c in collections.Counter(zip(St[m].tolist(), L[m].tolist())).items():
            ov[s, d] += c
        D = np.load(run / f"da3/results_output/frame_{t}.npz")["depth"]
        own, oth = bodies(L, z["hand"].astype(bool), D, people, args); other = oth != 0
        moving = set(z["moving"].tolist())
        def touch(md, body):                                          # in 2D and in depth (not a person far behind)
            band = md & body & (D > 0); ob = ndimage.binary_dilation(band, iterations=args.touch) & md & ~body & (D > 0)
            return bool(band.sum() >= 5 and ob.sum() >= 5 and abs(np.median(D[band]) - np.median(D[ob])) < args.touch_m)
        for d in np.unique(L[L > 0]):
            if d in people or d not in moving:
                continue
            md = ndimage.binary_dilation(L == d, iterations=args.touch)
            contact[d][0] += touch(md, own); contact[d][1] += touch(md, other)
    for o in objs.values():                                           # the VLM's who for the object's hand seeds
        for i in o["tracks"]:
            if 100000 <= i < 300000 and i - 100000 < len(inter):
                w = inter[i - 100000].get("who", "")
                if w in ("wearer", "other"):
                    contact[o["id"]][0 if w == "wearer" else 1] += 1
    to_dyn = {}
    for (s, d), c in ov.items():
        if c >= args.own_share * tot[s] and (s not in to_dyn or c > ov[s, to_dyn[s]]):
            to_dyn[s] = d
    kind = {}
    for i, o in objs.items():
        if i in people:
            kind[20000 + i] = ("person", "person")
        else:
            a, b = contact[i]
            kind[10000 + i] = ("wearer_object" if a >= b and a > 0 else "other_object" if b > a else "moved_unseen", o["name"].split("+")[0])
    kind[OWN] = ("own_body", "hands / arms"); kind[20000] = ("person", "person (unidentified)")
    # pass 2: paint
    frames = collections.Counter()
    for t in range(n):
        z = np.load(dd / f"frame_{t:06d}.npz"); L = z["label"].astype(np.int64); S = L.shape[0]
        St = load_static(t, S); ids = np.zeros((S, S), np.uint16)
        st = (St > 0) & ~np.isin(St, list(to_dyn))
        ids[st] = St[st]
        for s, d in to_dyn.items():
            ids[St == s] = 10000 + d
        obj = (L > 0) & ~np.isin(L, list(people)); ids[obj] = 10000 + L[obj]
        D = np.load(run / f"da3/results_output/frame_{t}.npz")["depth"]
        own, oth = bodies(L, z["hand"].astype(bool), D, people, args)
        ids[oth > 0] = 20000 + oth[oth > 0]; ids[oth < 0] = 20000; ids[own] = OWN
        Image.fromarray(ids).save(out / "ids" / f"{t:06d}.png")
        for i in np.unique(ids[ids > 0]):
            frames[int(i)] += 1
    info = {int(i): {"kind": kind.get(int(i), ("static", ""))[0], "name": kind.get(int(i), ("static", ""))[1], "frames": c}
            for i, c in sorted(frames.items())}
    for d in set(to_dyn.values()):
        info.setdefault(10000 + d, {})["static_ids"] = sorted(int(s) for s, x in to_dyn.items() if x == d)
    json.dump({"params": vars(args), "ids": info, "contacts": {int(k): v for k, v in contact.items()}}, open(out / "scene.json", "w"), indent=1)
    cnt = collections.Counter(v["kind"] for v in info.values() if "kind" in v)
    print(f"{n} frames -> {out}: {dict(cnt)}; {len(to_dyn)} linker ids taken by dynamic objects")
    for i, v in info.items():
        if v.get("kind", "static") != "static":
            print(f"  {i:6d} {v['kind']:14s} {v['name'][:24]:24s} frames {v['frames']:4d} contacts {contact.get(i % 10000, '')} linker ids {v.get('static_ids', [])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--static", default="lean4_final", help="linker tag (sam31/<static>/merged/ids)")
    ap.add_argument("--dyn", default="objects8", help="dyn_text_track.py tag")
    ap.add_argument("--tag", default="scene")
    ap.add_argument("--own_share", type=float, default=0.5, help="share of a linker id's pixels on a dynamic object to be that object")
    ap.add_argument("--touch", type=int, default=6, help="px (working resolution) for touching")
    ap.add_argument("--reach_arm", type=float, default=0.7, help="m: nearer body / hand pixels are the wearer's")
    ap.add_argument("--touch_m", type=float, default=0.15, help="depth difference (m) for touching")
    main(ap.parse_args())
