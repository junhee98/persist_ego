"""Dynamic objects over the whole sequence: the things dyn_track.py saw move, found again by name in every frame.

Inputs: dyn/<src> (dyn_track.py tracks), dyn/<src>/names.json (track_names.py: kind, candidate names), hands/<hands>.
--stage tracklets (da3sam3 env):
 1 classes   own-body tracks join the body class (with the hands); other-person tracks are named "person"; a kind
             without a --kind_share majority is left out.
 2 name      of the VLM's candidate names, those SAM 3 finds the track by: detections on up to 20 of the track's frames,
             share of them where a detection matches its mask (IoU >= --min_iou). Tracks with one VLM name share one
             label: every candidate found in >= --syn_hit of their frames on average (synonyms detect more), else the
             best; none >= --min_hit: the track is dropped.
 1b inter.   with --interact, every hand interaction (hand_interact.py: the VLM's noun and box) whose box a detection of
             the noun fits (box IoU >= --box_iou) seeds an object at that frame; a tracklet holding such a seed counts
             as handled = moved (an object in the wearer's hand need not show motion).
 1c merge    with --merge_names, labels whose detections find the same things (over every 10th frame where both detect,
             matched detections >= --name_same of the union of both) are one label, by complete linkage (every pair of
             names in a label agrees): names vary (bowl / black bowl / pot, cutting / chopping board), the thing does
             not. A generic name (utensil) finding several things joins none of them; its groups and the specific
             names' groups of one thing are merged later (same()).
 3 detect    every frame, every chosen name: SAM 3 text detections (score >= --thr), hand pixels out, one piece; each with
             its 3D median (aligned depth, pose). Cached in det/ (per name, added as needed).
 4 tracklets per name, detections chained frame to frame by the flow-carried mask (IoU >= --link_iou, --margin over the
             second); up to --miss frames bridged. Overlaps of tracks and tracklets (>= 2 frames) are recorded.
--stage group (after tracklet_embed.py on masks.npz: DINOv3 mask-mean feature per tracklet detection):
 5 own       a track owns the tracklets it overlaps that are themselves seen MOVING (>= --min_moving frames whose mask is
             >= half dynamic pixels); a still tracklet beside a moving object is another instance. Tracks owning one tracklet are one object.
 6 group     repeatedly the best join of a group with an unowned tracklet of its name or another group: never seen in one
             frame together; a still tracklet only where the object was put down / picked up (3D within --rest m of the
             group where they meet in time) and looking alike (DINOv3 cos >= --look); a moving one continuing where the
             group was (--reach m) or, more than --long frames apart, looking very alike (--look_far; also the bar for
             groups of another name). The next-best group must be --margin worse.
 7 gaps      between two frames of a group <= --gap apart: candidates (detections with score >= --low_thr, SAM's answer to
             the box of the carried masks) that overlap both the mask carried forwards from the earlier end and the one
             carried backwards from the later end (IoU >= --fill_iou each); held at both ends, nothing is dragged along.
--stage final (after tracklet_embed.py on the gap candidates):
 8 frames    a frame's mask (detection or gap candidate) is kept only if it looks like its group (DINOv3 cos >=
             --frame_look) and keeps the object's size (3D extent <= --size x the group's median: a mask that took in
             the floor or the counter beside the object is left out).
Tracks no candidate name finds are dropped. Every output mask is a detection or a SAM answer held at both ends.
Writes dyn/<tag>/frame_%06d.npz: label (object ids), moving, hand (hands + own-body tracks); tracks.json."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dyn_track import Frames, iou, one_piece, warp

PERSIST_EGO = Path(__file__).resolve().parents[1]


def same(a, b):
    """Two detections of one thing: IoU >= .5, or one lies >= 80% inside the other (a name finding the object's part)."""
    i = (a & b).sum()
    return i >= 0.5 * (a | b).sum() or i >= 0.8 * min(a.sum(), b.sum())


class Det:
    """SAM 3 text detections per frame and name (score >= --low_thr): (mask, 3D median, score); cached per frame, names
    added as needed. A label is a set of names (synonyms): its detections are those of its names, each thing once (same())."""

    def __init__(self, fr, run, ddir, args):
        self.fr, self.run, self.ddir, self.args, self.mem, self.names_of, self.lab = fr, run, ddir, args, {}, {}, {}

    def label(self, t, label, thr):
        key = (t, label, thr)
        if key not in self.lab:
            if len(self.lab) > 20000:
                self.lab.clear()
            names = self.names_of.get(label, [label]); g = self.get(t, names); out = []
            for d in sorted((d for nm in names for d in g[nm] if d[2] >= thr), key=lambda d: -d[2]):
                if all(not same(d[0], o[0]) for o in out):   # one thing found by two names (or as a part): kept once
                    out.append(d)
            self.lab[key] = out
        return self.lab[key]

    def get(self, t, names):
        S = self.fr.S; f = self.ddir / f"frame_{t:06d}.npz"
        z = self.mem.get(t)
        if z is None:
            z = np.load(f, allow_pickle=True)["det"].item() if f.exists() else {}
        miss = [nm for nm in names if nm not in z]
        if miss:
            z.update(self.compute(t, miss))
            np.savez_compressed(f, det=np.array(z, dtype=object))
        self.mem[t] = z
        return {nm: [(np.unpackbits(m)[:S * S].reshape(S, S).astype(bool), x, float(q)) for m, x, q in z[nm]] for nm in names}

    def compute(self, t, names):
        fr, S = self.fr, self.fr.S; proc = fr.sam.proc
        img = Image.open(self.run / f"frames/{t:06d}.jpg").convert("RGB")
        iy = ((np.arange(S) + 0.5) * img.size[1] / S).astype(int); ix = ((np.arange(S) + 0.5) * img.size[0] / S).astype(int)
        dz = np.load(self.run / f"da3/results_output/frame_{t}.npz"); D, K = dz["depth"], dz["intrinsics"]; T = fr.c2w[t]
        hand = fr.hand(t); out = {}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc.set_image(img)
            for nm in names:
                if nm not in fr.text:
                    fr.text[nm] = proc.model.backbone.forward_text([nm], device=proc.device)
                proc.reset_all_prompts(st); st["backbone_out"].update(fr.text[nm]); st["geometric_prompt"] = proc.model._get_dummy_prompt()
                o = proc._forward_grounding(st); ds = []
                for m, q in zip(o["masks"], o["scores"]):
                    if float(q) < self.args.low_thr:
                        continue
                    mm = one_piece((m[0][iy][:, ix] > 0.5).cpu().numpy() & ~hand)
                    if mm.sum() < 100:
                        continue
                    ys, xs = np.nonzero(mm & (D > 0)); dd = D[ys, xs]
                    X = np.stack([(xs - K[0, 2]) / K[0, 0] * dd, (ys - K[1, 2]) / K[1, 1] * dd, dd, np.ones_like(dd)], 1) @ T.T
                    ds.append((np.packbits(mm), np.median(X[:, :3], 0).astype(np.float32) if len(dd) else np.full(3, np.nan, np.float32), float(q)))
                out[nm] = ds
        return out


def best(ref, masks, thr, margin):
    if not masks or not ref.any():
        return None
    s = sorted(((iou(ref, m), k) for k, m in enumerate(masks)), reverse=True)
    if s[0][0] < thr or (len(s) > 1 and s[0][0] - s[1][0] < margin):
        return None
    return s[0][1]


def setup(args):
    from sam_points import Sam
    run = Path(args.output) / args.name; src = run / "dyn" / args.src; out = run / "dyn" / args.tag
    (out / "det").mkdir(parents=True, exist_ok=True); (out / "flow").mkdir(exist_ok=True)
    S = np.load(src / "frame_000000.npz")["label"].shape[0]
    fr = Frames(run, S, Sam("cuda")); fr.text = {}; fr.hands = run / "hands" / args.hands; fr.det = run / "dyn" / args.det
    fr.c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4); fr.dbg_dir = None; fr.dbg_n = 0
    fr.sam.proc.set_confidence_threshold(args.low_thr)
    raw = fr.flow
    def flow(a, b):                                        # RAFT flows cached on disk
        f = out / "flow" / f"{a}_{b}.npy"
        if f.exists():
            return np.load(f).astype(np.float32)
        x = raw(a, b); np.save(f, x.astype(np.float16)); return x
    fr.flow = flow
    return run, src, out, fr, Det(fr, run, out / "det", args)


def stage_tracklets(args):
    run, src, out, fr, det = setup(args)
    names = json.load(open(src / "names.json")); n = len(list(src.glob("frame_*.npz")))
    seeds = collections.defaultdict(dict)
    for t in range(n):
        L = np.load(src / f"frame_{t:06d}.npz")["label"]
        for i in np.unique(L[L > 0]):
            seeds[int(i)][t] = L == i
    obj, body, skip, keep = {}, [], [], []                  # 1 classes, 2 name
    hits = {}                                               # track -> {candidate: hit share}
    for i, v in names.items():
        i = int(i); kinds = collections.Counter(x.split(":")[0] for x in v["votes"])
        top, c = kinds.most_common(1)[0] if kinds else ("object", 0)
        if c < args.kind_share * max(len(v["votes"]), 1):
            skip.append(i); continue
        if top == "own-body":
            body.append(i); continue
        cands = ["person"] if top == "other-person" else v.get("candidates", [v["name"]])[:5]
        ts = sorted(seeds[i]); ts = [ts[int(q)] for q in np.linspace(0, len(ts) - 1, min(20, len(ts)))]
        hit = {nm: np.mean([max([iou(seeds[i][t], d[0]) for d in det.label(t, nm, args.thr)] + [0]) >= args.min_iou for t in ts]) for nm in cands}
        hits[i] = (v["name"] if top != "other-person" else "person", hit)
    for name in {nm for nm, _ in hits.values()}:            # tracks the VLM gave one name share the detector name that
        ids = [i for i, (nm, _) in hits.items() if nm == name]   # finds them best together (bowl / wooden bowl split one bowl)
        found = [i for i in ids if max(hits[i][1].values()) >= args.min_hit]
        for i in set(ids) - set(found):
            keep.append(i); print(f"track {i}: no name finds it {hits[i][1]} -> dropped", flush=True)
        if not found:
            continue
        mean = {k: np.mean([hits[i][1].get(k, 0) for i in found]) for k in hits[found[0]][1]}
        syn = [k for k in sorted(mean, key=mean.get, reverse=True) if mean[k] >= max(args.syn_hit, args.min_hit)] or [max(mean, key=mean.get)]
        lab = "+".join(syn); det.names_of[lab] = syn                # every name that finds them: synonyms detect more
        for i in found:
            obj[i] = lab
            print(f"track {i}: name hits {({k: round(float(x), 2) for k, x in hits[i][1].items()})} -> {lab}", flush=True)
    inter = set()                                           # 1b hand interactions (hand_interact.py): the detection of the
    if args.interact:                                       #   name that fits the VLM's box is the object at that frame
        def box_iou(a, b):
            w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = w * h
            return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-9)
        for n_, o in enumerate(json.load(open(out / "interactions.json"))):
            nm = o["name"]; lab = next((l for l, ns in det.names_of.items() if nm in ns), nm); det.names_of.setdefault(lab, [nm])
            ds = det.label(o["t"], lab, args.thr); best_ = None
            for k, d in enumerate(ds):
                ys, xs = np.nonzero(d[0]); b = box_iou((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), o["box"])
                if b >= args.box_iou and (best_ is None or b > best_[0]):
                    best_ = (b, k)
            if best_:
                pid = 100000 + n_; obj[pid] = lab; seeds[pid][o["t"]] = ds[best_[1]][0]; inter.add(pid)
        print(f"hand interactions: {len(inter)} seeds, labels {sorted({obj[i] for i in inter})}", flush=True)
    if args.persons and not any("person" in det.names_of.get(l, [l]) for l in obj.values()):
        det.names_of["person"] = ["person"]                 # 1d people: always looked for (see below)
    if args.merge_names:                                    # 1c names that find the same things are one label: over every
        labs = sorted(set(obj.values()) - {l for l in obj.values() if "person" in det.names_of.get(l, [l])})   #   10th frame, the share of the
        n_ = len(list(src.glob("frame_*.npz")))
        hit, both = collections.Counter(), collections.Counter()                     #   fewer detections (of two labels
        for t in range(0, n_, 10):                                                   #   present together) that the other
            ds = {l: [d[0] for d in det.label(t, l, args.thr)] for l in labs}       #   finds as well (same())
            for a in range(len(labs)):
                for b in range(a + 1, len(labs)):
                    A, B = ds[labs[a]], ds[labs[b]]
                    if A and B:
                        m_ = min(sum(any(same(x, y) for y in B) for x in A), sum(any(same(y, x) for x in A) for y in B))
                        both[a, b] += len(A) + len(B) - m_; hit[a, b] += m_
        par = list(range(len(labs)))
        fnd = lambda x: x if par[x] == x else fnd(par[x])
        ok = lambda a, b: both[min(a, b), max(a, b)] < 5 or hit[min(a, b), max(a, b)] / both[min(a, b), max(a, b)] >= args.name_same
        for (a, b), c in sorted(both.items(), key=lambda x: -hit[x[0]] / x[1]):   # complete linkage: every pair agrees
            if c >= 5 and hit[a, b] / c >= args.name_same and fnd(a) != fnd(b):  #   (a generic name, utensil, does not chain
                A_ = [x for x in range(len(labs)) if fnd(x) == fnd(a)]; B_ = [x for x in range(len(labs)) if fnd(x) == fnd(b)]   # knife to spoon)
                if all(ok(x, y) for x in A_ for y in B_):
                    par[fnd(b)] = fnd(a)
        merged = {}
        for i_ in range(len(labs)):
            merged.setdefault(fnd(i_), []).append(labs[i_])
        to = {}
        for ls in merged.values():
            names = list(dict.fromkeys(nm for l in ls for nm in det.names_of.get(l, [l])))
            nl = "+".join(names); det.names_of[nl] = names
            for l in ls:
                to[l] = nl
        obj = {i: to.get(l, l) for i, l in obj.items()}
        print("labels merged: " + "; ".join(" = ".join(ls) for ls in merged.values() if len(ls) > 1), flush=True)
    plab = next((l for l in set(obj.values()) | set(det.names_of) if "person" in det.names_of.get(l, [l])), None) if args.persons else None
    kinds = sorted(set(obj.values()) | ({plab} if plab else set())); tl = {}
    for nm in kinds:                                        # 3 detect, 4 tracklets
        alive, done = [], []
        for t in range(n):
            ms = [d[0] for d in det.label(t, nm, args.thr)]; taken = set()
            if t > 0:
                fl = fr.flow(t, t - 1)
                for a in alive:
                    a[1] = warp(a[1], fl)
                for j in sorted(range(len(alive)), key=lambda j: -max([iou(alive[j][1], m) for m in ms] + [0])):
                    a = alive[j]; k = best(a[1], ms, args.link_iou, args.margin)
                    if k is not None and k not in taken:
                        taken.add(k); a[0].append((t, k)); a[1] = ms[k]; a[2] = 0
                    else:
                        a[2] += 1
                done += [a for a in alive if a[2] > args.miss]; alive = [a for a in alive if a[2] <= args.miss]
            alive += [[[(t, k)], ms[k], 0] for k in range(len(ms)) if k not in taken]
        tl[nm] = [a[0] for a in done + alive if len(a[0]) >= 2]
        print(f"{nm}: {len(tl[nm])} tracklets", flush=True)
    owner, handled = {}, set()
    for i, nm in obj.items():
        for j, seg in enumerate(tl[nm]):
            hit = sum(1 for t, k in seg if t in seeds[i] and iou(seeds[i][t], det.label(t, nm, args.thr)[k][0]) >= args.min_iou)
            if hit >= (1 if i in inter else 2):             # an interaction seed is one frame
                owner.setdefault(f"{nm}|{j}", []).append(i)
                if i in inter:
                    handled.add(f"{nm}|{j}")
    if plab:                                                # 1d every person tracklet of >= --person_min frames seeds a
        nb = 0                                              #   person (a person sitting still is still a person); one
        for j, seg in enumerate(tl[plab]):                  #   within arm's reach of the camera (--reach_arm) is the wearer
            if len(seg) < args.person_min:
                continue
            ds = [np.linalg.norm(np.asarray(det.label(t, plab, args.thr)[k][1], float) - fr.c2w[t][:3, 3]) for t, k in seg]
            if np.median(ds) >= args.reach_arm:
                pid = 300000 + j; obj[pid] = plab; owner.setdefault(f"{plab}|{j}", []).append(pid); handled.add(f"{plab}|{j}"); nb += 1
        print(f"persons: {nb} of {len(tl[plab])} person tracklets seed people", flush=True)
    json.dump({"obj": obj, "body": body, "unclear": skip, "own_masks": keep, "owner": owner, "labels": det.names_of, "handled": sorted(handled),
               "tracklets": {nm: [[[int(t), int(k)] for t, k in seg] for seg in v] for nm, v in tl.items()}},
              open(out / "tracklets.json", "w"))
    np.savez_compressed(out / "masks.npz", **{f"{nm}|{t}|{k}": np.packbits(det.label(t, nm, args.thr)[k][0]) for nm, v in tl.items() for seg in v for t, k in seg})
    print(f"-> {out / 'tracklets.json'}, masks.npz (for tracklet_embed.py)")


def load_groups(args, out, det):
    T = json.load(open(out / "tracklets.json")); det.names_of = T["labels"]
    segs = {(nm, j): [tuple(x) for x in v] for nm, vs in T["tracklets"].items() for j, v in enumerate(vs)}
    return T, {int(k): v for k, v in T["obj"].items()}, segs


def stage_group(args):
    run, src, out, fr, det = setup(args)
    T, obj, segs = load_groups(args, out, det); E = np.load(out / "emb.npz"); S = fr.S; n = len(list(src.glob("frame_*.npz")))
    emb = lambda nm, t, k: E[f"{nm}|{t}|{k}"].astype(np.float32)
    pos = {s: [(t, det.label(t, s[0], args.thr)[k][1]) for t, k in seg] for s, seg in segs.items()}
    dyn = {}                                                # frames of the tracklet whose mask is >= half dynamic pixels
    def dyn_frames(s):                                      #   (dyn_mask.py): a big still table's 3D centre wanders with
        k = 0                                               #   the view, its pixels do not move
        for t, j in segs[s]:
            if t not in dyn:
                dyn[t] = fr.res(t) >= 1
            m = det.label(t, s[0], args.thr)[j][0]; k += (m & dyn[t]).sum() >= 0.5 * m.sum()
        return k
    nd = {s: dyn_frames(s) for s in segs}
    handled = {tuple([k.rsplit("|", 1)[0], int(k.rsplit("|", 1)[1])]) for k in T.get("handled", [])}
    mov = {s: s in handled or nd[s] >= args.min_moving for s in segs}   # held by the wearer's hand: owned like a moving one
    # groups from the tracks: a track owns the MOVING tracklets it overlaps (a still one beside it is another instance)
    parent = {i: i for i in obj}
    root = lambda x: x if parent[x] == x else root(parent[x])
    for key, ids in T["owner"].items():
        nm, j = key.rsplit("|", 1)
        if mov[nm, int(j)]:
            for i in ids[1:]:
                a_, b_ = root(ids[0]), root(i)
                if a_ != b_: parent[max(a_, b_)] = min(a_, b_)
    groups, how = {}, {}
    for key, ids in T["owner"].items():
        nm, j = key.rsplit("|", 1); s_ = (nm, int(j))
        if mov[s_]:
            g = root(ids[0]); groups.setdefault(g, {"name": obj[g], "segs": [], "tracks": sorted({root(i) for i in ids} | set(ids))})["segs"].append(s_)
            how[s_] = f"moving, owned by track {ids[0]}"
    seg_sum = {s_: (np.sum([emb(s_[0], t, k) for t, k in seg], 0), len(seg)) for s_, seg in segs.items()}   # computed once
    def stats(members):
        fs, P, f = set(), [], 0
        for s_ in members:
            fs |= {t for t, _ in segs[s_]}; P += pos[s_]; f = f + seg_sum[s_][0]
        return fs, f / np.linalg.norm(f), sorted(P, key=lambda x: x[0])
    one = {s_: stats([s_]) for s_ in segs}
    def near_in_time(P, Q):
        """3D distance between Q and P where they meet in time (P's last before Q starts / first after Q ends)."""
        q0, q1 = Q[0], Q[-1]; ds = []
        before = [p for p in P if p[0] < q0[0]]; after = [p for p in P if p[0] > q1[0]]
        if before: ds.append((float(np.linalg.norm(q0[1] - before[-1][1])), q0[0] - before[-1][0]))
        if after: ds.append((float(np.linalg.norm(q1[1] - after[0][1])), after[0][0] - q1[0]))
        ds = [x for x in ds if np.isfinite(x[0])]
        return min(ds) if ds else (np.inf, np.inf)
    joins = 0
    while True:                                             # one best join at a time
        gs = {g: stats(v["segs"]) for g, v in groups.items()}
        owned = {s_ for v in groups.values() for s_ in v["segs"]}
        cands = []
        for g, v in groups.items():
            fs, f, P = gs[g]
            xs = [("seg", s_) for s_ in segs if s_[0] == v["name"] and s_ not in owned] + [("grp", h) for h in groups if h > g]
            for kind, x in xs:
                fx, ex, Px = one[x] if kind == "seg" else gs[x]
                if fs & fx:                                 # seen together: another instance
                    continue
                cs = float(f @ ex); d, dt = near_in_time(P, Px) if Px[0][0] > P[0][0] else near_in_time(Px, P)
                if kind == "seg" and not mov[x]:            # a still tracklet: the object lying where it was put / picked up
                    ok = cs >= args.look and d <= args.rest
                else:                                       # moving: continues where it was, or long after looks alike
                    need = args.look if kind == "seg" or groups[x]["name"] == v["name"] else args.look_far
                    ok = cs >= need and (d <= args.reach or (dt > args.long and cs >= args.look_far))
                if ok:
                    cands.append((cs, g, kind, x, d, dt))
        cands.sort(reverse=True); done_ = False
        for cs, g, kind, x, d, dt in cands:                 # x's next-best group must be clearly worse
            alt = [c for c, g2, k2, x2, *_ in cands if x2 == x and g2 != g]
            if alt and cs - max(alt) < args.margin:
                continue
            if kind == "seg":
                groups[g]["segs"].append(x); how[x] = f"{'moving' if mov[x] else 'still'}, joined: cos {cs:.2f} 3D {d:.2f} m gap {dt}"
            else:
                for s_ in groups[x]["segs"]:
                    how[s_] = f"group {x} merged: cos {cs:.2f} 3D {d:.2f} m gap {dt} ({how.get(s_)})"
                groups[g]["segs"] += groups[x]["segs"]; groups[g]["tracks"] += groups[x]["tracks"]; del groups[x]
            joins += 1; done_ = True; break
        if not done_:
            break
    # one thing, two groups (of any labels): groups whose masks are the same thing (IoU >= .5; not containment: a knife in a bowl) in >= --same_obj of the frames where both
    #   are seen (>= 3) are one object (a fork found as "wooden fork" and as "spatula / fork")
    at = lambda g: {t: det.label(t, s_[0], args.thr)[k][0] for s_ in groups[g]["segs"] for t, k in segs[s_]}
    A = {g: at(g) for g in groups}; merged_ = 0
    for g in sorted(groups, key=lambda g: -len(A[g])):
        if g not in groups:
            continue
        for h in sorted(groups, key=lambda h: -len(A[h])):
            if h == g or h not in groups:
                continue
            co = set(A[g]) & set(A[h])
            if len(co) >= 3 and sum(iou(A[g][t], A[h][t]) >= 0.5 for t in co) >= args.same_obj * len(co):
                for s_ in groups[h]["segs"]:
                    how[s_] = f"group {h} ({groups[h]['name'][:20]}) is the same thing as {g} ({how.get(s_)})"
                groups[g]["segs"] += groups[h]["segs"]; groups[g]["tracks"] += groups[h]["tracks"]
                for t, m in A[h].items():
                    A[g][t] = A[g][t] | m if t in A[g] else m
                del groups[h]; merged_ += 1
    print(f"groups found to be the same thing: {merged_}", flush=True)
    if args.split:                                          # a piece cut off an object keeps its id: a tracklet / group of the
        A = {g: at(g) for g in groups}                     #   same label whose first mask lies >= --split_in inside the
        owned = {s_ for v in groups.values() for s_ in v["segs"]}   #   of the frame before (flow-carried)
        def parent_of(t0, m, name, skip=None):
            if t0 == 0:
                return None
            for g, v in groups.items():
                if g == skip or v["name"] != name or (t0 - 1) not in A[g]:
                    continue
                if (m & warp(A[g][t0 - 1], fr.flow(t0, t0 - 1))).sum() >= args.split_in * m.sum():
                    return g
            return None
        pieces = 0
        for s_ in sorted((x for x in segs if x not in owned), key=lambda x: segs[x][0][0]):
            t0, k0 = segs[s_][0]; g = parent_of(t0, det.label(t0, s_[0], args.thr)[k0][0], s_[0])
            if g is not None:
                groups[g]["segs"].append(s_); A[g].update({t: det.label(t, s_[0], args.thr)[k][0] for t, k in segs[s_]}); how[s_] = f"piece of group {g}"; pieces += 1
        for h in sorted(groups, key=lambda h: min(A[h]) if A[h] else 0):
            if h not in groups or not A[h]:
                continue
            t0 = min(A[h]); g = parent_of(t0, A[h][t0], groups[h]["name"], skip=h)
            if g is not None and g in groups:
                for s_ in groups[h]["segs"]:
                    how[s_] = f"piece of group {g} ({how.get(s_)})"
                groups[g]["segs"] += groups[h]["segs"]; groups[g]["tracks"] += groups[h]["tracks"]; A[g].update(A[h]); del groups[h]; pieces += 1
        print(f"pieces kept with the object they were cut from: {pieces}", flush=True)
    # a group is a dynamic object only with evidence that it moved (a hand interaction finds an object, it does not make
    #   it dynamic by itself: a hand on a muffin tin leaves it in place):
    #   - seen moving: >= --min_moving frames whose mask is mostly dynamic pixels;
    #   - a new place: consecutive places (in time) > --rest m apart; places = where it rested (still tracklets) and
    #     where a hand held it (start / end of the holding). Consecutive only: small depth drifts along a chain of
    #     still tracklets do not add up to a move;
    #   - a place seen empty: >= --empty frames, before it first rested there or after it last did, in which the place
    #     is in view and unoccluded (depth there not nearer) and no detection of its label (score >= --low_thr) lies
    #     within --rest m of it (carried off or brought in out of view, or too small to follow while carried)
    def place_empty(P, label, frames, seen):
        k_ = 0
        for t in frames:
            if t in seen:
                continue
            c = np.linalg.inv(fr.c2w[t]) @ np.append(P, 1); z = c[2]
            if z <= 0.1:
                continue
            Kt = np.load(run / f"da3/results_output/frame_{t}.npz")
            u, v = Kt["intrinsics"][0, 0] * c[0] / z + Kt["intrinsics"][0, 2], Kt["intrinsics"][1, 1] * c[1] / z + Kt["intrinsics"][1, 2]
            D = Kt["depth"]
            if not (8 <= u < D.shape[1] - 8 and 8 <= v < D.shape[0] - 8):
                continue
            d = D[int(v), int(u)]
            if d <= 0 or d < z - max(0.05, 0.1 * z):
                continue                                    # out of the valid view, or something in front of it
            if all(np.linalg.norm(np.asarray(x, float) - P) > args.rest for _, x, _ in det.label(t, label, args.low_thr)):
                k_ += 1
                if k_ >= args.empty:
                    break
        return k_
    for g in list(groups):
        if args.persons and "person" in det.names_of.get(groups[g]["name"], [groups[g]["name"]]):
            continue                                        # a person need not move to be one
        k = sum(nd[s_] for s_ in groups[g]["segs"])
        sm = [s_ for s_ in groups[g]["segs"] if nd[s_] < args.min_moving and len(segs[s_]) >= 5]
        pts = [(float(np.median([t for t, _ in pos[s_]])), np.nanmedian(np.array([x for _, x in pos[s_]], float), 0), s_) for s_ in sm]
        for s_ in groups[g]["segs"]:
            if s_ in handled:
                xs = np.array([x for _, x in pos[s_]], float); ts = [t for t, _ in pos[s_]]; q = max(1, len(xs) // 3)
                pts += [(ts[0], np.nanmedian(xs[:q], 0), None), (ts[-1], np.nanmedian(xs[-q:], 0), None)]
        pts.sort(key=lambda p: p[0])
        far = max((float(np.linalg.norm(a[1] - b[1])) for a, b in zip(pts, pts[1:])), default=0)
        empty = 0
        if k < args.min_moving and not far > args.rest and sm:
            seen = {t for s_ in groups[g]["segs"] for t, _ in segs[s_]}
            first = min(sm, key=lambda s_: segs[s_][0][0]); last = max(sm, key=lambda s_: segs[s_][-1][0])
            P0 = np.nanmedian(np.array([x for _, x in pos[first]], float), 0); P1 = np.nanmedian(np.array([x for _, x in pos[last]], float), 0)
            empty = max(place_empty(P0, groups[g]["name"], range(segs[first][0][0] - 1, -1, -1), seen),
                        place_empty(P1, groups[g]["name"], range(segs[last][-1][0] + 1, n), seen))
        if k < args.min_moving and not far > args.rest and empty < args.empty:
            print(f"group {g} ({groups[g]['name'][:40]}): no motion (seen moving in {k} frames, places {far:.2f} m apart, place seen empty in {empty} frames) -> dropped", flush=True)
            del groups[g]
        elif k < args.min_moving and not far > args.rest:
            print(f"group {g} ({groups[g]['name'][:40]}): moved (place seen empty in {empty} frames)", flush=True)
    print(f"joins {joins}; groups: " + "; ".join(f"{g} {v['name']} tracks {v['tracks']} tracklets {len(v['segs'])}" for g, v in groups.items()), flush=True)
    # gap candidates, held at both ends: between two frames of a group <= --gap apart, a detection (score >= --low_thr)
    #   or SAM's box answer that overlaps both the mask carried forwards from the earlier end and the one carried
    #   backwards from the later end (IoU >= --fill_iou each); DINOv3 decides later (stage final)
    fill = {}
    for g, v in groups.items():
        at = {}
        for s_ in v["segs"]:
            for t, k in segs[s_]:
                at[t] = det.label(t, s_[0], args.thr)[k][0]
        ts = sorted(at)
        for a, b in zip(ts, ts[1:]):
            if not 1 < b - a <= args.gap + 1:
                continue
            fw, bw, m = {}, {}, at[a]
            for t in range(a + 1, b):
                m = warp(m, fr.flow(t, t - 1)); fw[t] = m
            m = at[b]
            for t in range(b - 1, a, -1):
                m = warp(m, fr.flow(t, t + 1)); bw[t] = m
            for t in range(a + 1, b):
                if not fw[t].any() or not bw[t].any():
                    continue
                cs_ = [d[0] for d in det.label(t, v["name"], args.low_thr)]
                ref = fw[t] | bw[t]; ys, xs = np.nonzero(ref)
                F = fr.encode(t); M, stab = fr.prompt([], (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
                hand = fr.hand(t)
                cs_ += [one_piece(M[q] & ~hand) for q in range(3) if stab[q] >= 0.5]
                sc = [(min(iou(c, fw[t]), iou(c, bw[t])), j) for j, c in enumerate(cs_) if c.sum() >= 100]
                if sc and max(sc)[0] >= args.fill_iou:
                    fill[f"{g}|{t}"] = np.packbits(cs_[max(sc)[1]])
    np.savez_compressed(out / "fill_masks.npz", **fill)
    json.dump({"groups": {str(g): {"name": v["name"], "tracks": v["tracks"], "segs": [[nm, j] for nm, j in v["segs"]]} for g, v in groups.items()},
               "how": {f"{nm}|{j}": h for (nm, j), h in how.items()}}, open(out / "groups.json", "w"))
    print(f"{len(groups)} groups, {len(fill)} gap candidates -> groups.json, fill_masks.npz (for tracklet_embed.py)", flush=True)


def stage_final(args):
    run, src, out, fr, det = setup(args)
    T, obj, segs = load_groups(args, out, det); G = json.load(open(out / "groups.json"))
    E = np.load(out / "emb.npz"); EF = np.load(out / "emb_fill.npz"); FM = np.load(out / "fill_masks.npz")
    n = len(list(src.glob("frame_*.npz"))); S = fr.S
    per_t = collections.defaultdict(dict); dropped, filled = 0, 0
    for g, v in G["groups"].items():                        # a frame's mask is kept when it looks like its group
        g = int(g); keys = [(nm, t, k) for nm, j in v["segs"] for t, k in segs[nm, j]]
        f = np.mean([E[f"{nm}|{t}|{k}"].astype(np.float32) for nm, t, k in keys], 0); f /= np.linalg.norm(f)
        for nm, t, k in keys:
            if float(E[f"{nm}|{t}|{k}"].astype(np.float32) @ f) < args.frame_look:
                dropped += 1; continue
            m = det.label(t, nm, args.thr)[k][0]; per_t[t][g] = per_t[t][g] | m if g in per_t[t] else m   # pieces: one id
        for key in FM.files:
            gg, t = map(int, key.split("|"))
            if gg == g and g not in per_t[t] and float(EF[key].astype(np.float32) @ f) >= args.frame_look:
                per_t[t][g] = np.unpackbits(FM[key])[:S * S].reshape(S, S).astype(bool); filled += 1
    print(f"frames left out on looks {dropped}, gap frames filled {filled}", flush=True)
    # a rigid object keeps its size: a frame whose mask spans > --size x the group's median 3D size took in another
    #   surface (the floor under a stool, the counter beside a jug) and is left out
    def size3d(t, m):
        z = np.load(run / f"da3/results_output/frame_{t}.npz"); D, K = z["depth"], z["intrinsics"]
        ys, xs = np.nonzero(m & (D > 0)); dd = D[ys, xs]
        if len(dd) < 10:
            return np.nan
        X = np.stack([(xs - K[0, 2]) / K[0, 0] * dd, (ys - K[1, 2]) / K[1, 1] * dd, dd], 1)
        return float(np.percentile(np.linalg.norm(X - np.median(X, 0), axis=1), 90))
    sz = {(t, g): size3d(t, m) for t, gm in per_t.items() for g, m in gm.items()}
    big = 0
    for g in {g for _, g in sz}:
        med = np.nanmedian([v for (t, gg), v in sz.items() if gg == g])
        for (t, gg), v in sz.items():
            if gg == g and v > args.size * med:
                del per_t[t][g]; big += 1
    print(f"frames left out on 3D size {big}", flush=True)
    body = T["body"]; info = []
    oid = {int(g): k + 1 for k, g in enumerate(sorted(G["groups"], key=int))}   # output ids 1.. (seed ids may exceed uint16)
    for t in range(n):
        lab = np.zeros((S, S), np.uint16); mv = []
        pix = fr.res(t) >= 1
        for g, m in sorted(per_t[t].items(), key=lambda x: -x[1].sum()):
            lab[m] = oid[g]
            if (m & pix).sum() >= 0.5 * m.sum():
                mv.append(oid[g])
        L = np.load(src / f"frame_{t:06d}.npz")["label"]
        np.savez_compressed(out / f"frame_{t:06d}.npz", label=lab, moving=np.array(mv, int), hand=fr.hand(t) | np.isin(L, body))
    for g, v in G["groups"].items():
        info.append({"id": oid[int(g)], "group": int(g), "name": v["name"], "tracks": v["tracks"], "tracklets": len(v["segs"]), "frames": sum(1 for t in per_t if int(g) in per_t[t])})
    prov = {str(oid[int(g)]): {f"{nm}|{j}": {"how": G["how"].get(f"{nm}|{j}"), "frames": [t for t, _ in segs[nm, j]]} for nm, j in v["segs"]}
            for g, v in G["groups"].items()}
    for key in FM.files:
        g, t = key.split("|")
        if g in G["groups"] and int(g) in per_t[int(t)]:
            prov[str(oid[int(g)])].setdefault("gap fill", {"how": "gap fill (both ends)", "frames": []})["frames"].append(int(t))
    json.dump(prov, open(out / "provenance.json", "w"))
    json.dump({"params": vars(args), "objects": info, "body": body, "unclear": T["unclear"], "no_name": T["own_masks"], "tracks": info},
              open(out / "tracks.json", "w"), indent=1)
    print(f"{len(info)} objects -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tracklets", "group", "final"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="trackhand", help="dyn/<src>: dyn_track.py tracks with names.json")
    ap.add_argument("--hands", default="hand")
    ap.add_argument("--det", default="fb2sam", help="dyn/<det>: dynamic pixels (moving flag, box carry)")
    ap.add_argument("--tag", default="objects")
    ap.add_argument("--thr", type=float, default=0.3, help="SAM 3 detection score for tracklets")
    ap.add_argument("--low_thr", type=float, default=0.1, help="SAM 3 detection score kept (gap candidates)")
    ap.add_argument("--syn_hit", type=float, default=0.5, help="every candidate name finding the tracks this often is used")
    ap.add_argument("--gap", type=int, default=30, help="gaps of up to this many frames inside a group get candidates")
    ap.add_argument("--fill_iou", type=float, default=0.3, help="a gap candidate overlaps both carried masks this much")
    ap.add_argument("--kind_share", type=float, default=0.6, help="a track's kind needs this share of the votes")
    ap.add_argument("--min_hit", type=float, default=0.3, help="a name needs to find the track in this share of its frames")
    ap.add_argument("--link_iou", type=float, default=0.4, help="tracklets: IoU of the carried mask with the next detection")
    ap.add_argument("--min_iou", type=float, default=0.3, help="a detection matches a track's mask")
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--miss", type=int, default=5, help="tracklets: frames without a detection bridged by the flow")
    ap.add_argument("--look", type=float, default=0.7, help="group: DINOv3 cos")
    ap.add_argument("--look_far", type=float, default=0.8, help="group: DINOv3 cos when far in 3D but long apart")
    ap.add_argument("--reach", type=float, default=0.5, help="group: 3D distance where one ends and the other starts (m)")
    ap.add_argument("--long", type=int, default=60, help="group: frames apart after which an object may have been moved unseen")
    ap.add_argument("--same_obj", type=float, default=0.5, help="share of co-visible frames two groups of other labels must be the same thing in")
    ap.add_argument("--empty", type=int, default=10, help="frames a still place must be seen empty to count as a move")
    ap.add_argument("--persons", action="store_true", help="people are looked for in every frame and need no motion")
    ap.add_argument("--reach_arm", type=float, default=0.7, help="persons: a person this near the camera (m, median) is the wearer's own body")
    ap.add_argument("--person_min", type=int, default=10, help="persons: frames a person tracklet needs to seed a person")
    ap.add_argument("--split", action="store_true", help="pieces cut off an object keep its id")
    ap.add_argument("--split_in", type=float, default=0.6, help="--split: share of the piece's first mask inside the object's")
    ap.add_argument("--merge_names", action="store_true", help="labels whose detections find the same things become one label")
    ap.add_argument("--name_same", type=float, default=0.5, help="--merge_names: share of the detections both labels find")
    ap.add_argument("--interact", action="store_true", help="also seed from hand interactions (dyn/<tag>/interactions.json)")
    ap.add_argument("--box_iou", type=float, default=0.5, help="an interaction's detection: box IoU with the VLM's box")
    ap.add_argument("--min_moving", type=int, default=3, help="a tracklet moves when its mask is mostly dynamic in this many frames")
    ap.add_argument("--rest", type=float, default=0.2, help="group: a still tracklet lies within this of where the object was (m)")
    ap.add_argument("--size", type=float, default=2.5, help="a frame's 3D extent may be up to this times its group's median")
    ap.add_argument("--frame_look", type=float, default=0.5, help="a frame's mask is kept when its DINOv3 cos with its group >= this")
    args = ap.parse_args()
    {"tracklets": stage_tracklets, "group": stage_group, "final": stage_final}[args.stage](args)
