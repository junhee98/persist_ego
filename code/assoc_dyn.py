"""Online linking of per-frame SAM 3 masks into objects that may move (masks from sam_points.py --change).

One object table; each object is static or dynamic, and the two kinds keep different memories:
  static    Method A (sam_points_assoc.py): 3D prompt votes + 3 cm voxel votes, fixed in the world
  dynamic   its last 3D points (+ velocity); matched by 3D overlap after a constant-velocity prediction
Per frame t:
  1 kind      a mask is dynamic-looking if it came from a dynamic prompt (idx -1) or >= --dyn_share of it appeared
              (change_detect.py)
  2 moving    every mask vs dynamic objects seen in the last --recent frames: their last points moved by velocity x
              elapsed frames, only the part frame t should see (in image, not behind the visible surface); overlap =
              min(share of mask points near them, share of them near the mask) within --near; if low, the same after
              aligning the centroids (<= --jump apart, >= --min_ov_shift: fast motion, noisy velocity); one-to-one,
              >= --min_ov;
              then masks lying mostly (--contain) on an assigned object's points join it (several SAM masks of one
              rigid object), and moving objects lying inside a mask matched to another moving object, or two moving
              objects seen this frame one inside the other, merge into the one with the earlier id. Done first and for every mask: a slowly moving object hides in its own
              previous place, so the change detector alone cannot tell
  3 static    remaining non-dynamic-looking masks vs static objects: Method A score (mean of prompt share and
              visible-voxel IoU), one-to-one, >= --min_score; with --keep, dynamic-looking masks too if they score
              >= --keep (noisy depth: a false "appeared" region on a static object stays that object)
  4 pick-up   a new dynamic object, for --pick_frames frames after its birth, takes the static object whose 3D prompts
              die (prompt_online.py --change: seen through, it left) within --pick_dist of where it was first seen
              (>= --pick_min prompts, half of them that object's and >= --pick_frac of all its prompts; only prompts
              born --pick_age frames before it).
              Deferred: the old place is often seen through only frames after the object visibly moved
  5 put-down  a dynamic object whose centroid stayed still (< --still m per frame) for --still_obs observations turns
              static; its masks of that frame start its prompt / voxel votes
  6 new       anything else is a new object (new dynamic masks of one frame lying inside each other are one);
              dynamic objects unseen for --handoff frames retire. Only static objects' observations vote
  7 output    an object gets its id when seen in --min_frames frames; frame t's ids are never revised
Writes sam31/<tag>/merged (ids, tracks.json, merged.pkl.gz) and the viewer's inst3d like sam_points_assoc.py, plus
merged/states.json (per frame: ids that were dynamic).
"""

import argparse
import collections
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from scipy.spatial import cKDTree

from export_inst3d import export_inst3d
from export_viewer import unproject
from sam_points import load_prompts
from sam_points_assoc import Voxels, Votes

PERSIST_EGO = Path(__file__).resolve().parents[1]
from export_viewer import S


def overlap(P, Q, near, both=False):
    """min(share of P within near of Q, share of Q within near of P); with both, also the share of P (containment)."""
    if not len(P) or not len(Q):
        return (0.0, 0.0) if both else 0.0
    a = (cKDTree(Q).query(P, distance_upper_bound=near)[0] < near).mean()
    b = (cKDTree(P).query(Q, distance_upper_bound=near)[0] < near).mean()
    return (min(a, b), a) if both else min(a, b)


def seen_part(Q, w2c, K, D, valid, tol=0.05):
    """Points of Q that a camera (w2c, K) with depth D should see: in image and not behind the visible surface."""
    Pc = Q @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]
    u = np.round(Pc[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
    v = np.round(Pc[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
    ok = (z > 0.05) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
    ok[ok] &= valid[v[ok], u[ok]]
    d = D[v.clip(0, S - 1), u.clip(0, S - 1)]
    ok &= (d > 0) & (d > z - tol - 0.03 * z)
    return Q[ok]


def save(run, tag, frames, states, info):
    """sam31/<tag>/merged: per-frame id maps (frame size), tracks.json (+ info), states.json, and merged.pkl.gz."""
    out = run / "sam31" / tag
    W = json.load(open(run / "frames/frames.json"))["K"]["w"]
    (out / "merged/ids").mkdir(parents=True, exist_ok=True)
    rle, n_inst = {}, collections.Counter()
    for t, (lab, assign) in enumerate(frames):
        lut = np.zeros(int(lab.max()) + 1, np.uint16)
        for k, i in assign.items():
            lut[k] = i
        big = np.array(Image.fromarray(lut[lab]).resize((W, W), Image.NEAREST))
        Image.fromarray(big).save(out / f"merged/ids/{t:06d}.png")
        ids = np.unique(big[big > 0])
        rle[t] = [{"obj_id": int(i), "prob": 1.0, "rle": mask_utils.encode(np.asfortranarray((big == i).astype(np.uint8)))} for i in ids]
        n_inst.update(ids.tolist())
    json.dump({"tag": tag, "method": "static (prompt + voxel votes) / dynamic (recent 3D overlap) objects", **info,
               "instances": {i: {"label": "", "n_frames": c} for i, c in n_inst.items()}}, open(out / "merged/tracks.json", "w"), indent=1)
    json.dump(states, open(out / "merged/states.json", "w"))
    with gzip.open(out / "merged.pkl.gz", "wb") as fh:
        pickle.dump({"prompt": "merged", "frame_size": [W, W], "frames": rle}, fh)


def main(args):
    run = Path(args.output) / args.name
    src = run / "sam_points" / args.src
    vox = Voxels(run, args.voxel)
    n_fr = len(vox.c2w)
    gv, gu = np.mgrid[1:S:2, 1:S:2]
    pxyz, pfirst = load_prompts(run / "viewer", args.prompts)
    death = np.load(run / "viewer/prompts" / args.prompts / "death.npy")
    pv, vv = Votes(), Votes()
    seen, rid, frames, states = [], {}, [], []
    dyn = {}                                               # dynamic object -> dict(P, t, c, vel)
    young = {}                                             # new dynamic object -> dict(t born, points seen so far)
    log = collections.Counter()
    feats = np.load(Path(args.output) / args.feat_run / "feat3d" / args.feat / "feats.npy", mmap_mode="r") if args.reid else None
    fi = np.arange(S) * (feats.shape[1] if args.reid else 64) // S
    proto, missing = {}, {}                                # object -> mean DINO feature; object -> frame it went missing
    orphan = {}                                            # dynamic object of unknown origin -> frame it was born
    alias = {}                                             # output id -> the output id it turned out to be
    young_t = {}                                           # dynamic object -> birth frame

    def reid(o, t, pool=None):
        """The object in pool (default: missing objects) o looks like (DINO cosine >= --reid, ahead of the runner-up by
        --reid_margin), if any."""
        if o not in proto:
            return None
        pool = missing if pool is None else pool
        c = [(float(proto[x] @ proto[o]), x) for x, tm in pool.items() if x != o and x in proto and t - tm <= args.reid_window]
        c.sort(reverse=True)
        if args.verbose and c:
            print(t, "reid?", o, rid.get(o), [(round(a, 2), x, rid.get(x)) for a, x in c[:3]])
        if c and c[0][0] >= args.reid and (len(c) == 1 or c[0][0] - c[1][0] >= args.reid_margin):
            return c[0][1]
        return None
    def relabel(a, b):
        """Object a is object b from now on: its votes, motion state and appearance move to b (b's id is kept)."""
        if a in rid and b in rid and rid[a] != rid[b]:
            alias[rid[a]] = rid[b]                        # for the final scene record (past frames relabelled)
        pv.lab[pv.lab == a] = b; vv.lab[vv.lab == a] = b
        if a in dyn:
            dyn[b] = dyn.pop(a)
        if a in proto:
            proto[b] = proto[a]
        if b not in rid and a in rid:
            rid[b] = rid[a]
        seen[b] = max(seen[b], seen[a])
        tb = orphan.get(b)                                # b of unknown origin (two orphans joined) stays an orphan
        for d in (missing, orphan, young):
            d.pop(b, None); d.pop(a, None)
        if tb is not None:
            orphan[b] = tb

    for t in range(args.frames or n_fr):
        z = np.load(src / f"frame_{t:06d}.npz")
        lab, idx = z["label"], z["idx"]
        R = vox(t, gv, gu)
        zt = np.load(run / f"da3/results_output/frame_{t}.npz"); D, K = zt["depth"], zt["intrinsics"]
        X = unproject(D, K, vox.c2w[t])[gv, gu]; okp = vox.valid[gv, gu] & (D[gv, gu] > 0)
        w2c = np.linalg.inv(vox.c2w[t])
        app = np.load(run / "change" / args.change / f"frame_{t:06d}.npz")["appeared"]
        vv.grow(len(vox.rows)); pv.grow(len(pxyz))
        lg = lab[gv, gu]
        vis = vv.lab[np.unique(R[R >= 0])]
        n_vis = collections.Counter(vis[vis >= 0].tolist())
        uv = z["uv"].astype(int).clip(0, S - 1)
        p_in = lab[uv[:, 1], uv[:, 0]]
        from_dyn = {k + 1 for k, i in enumerate(z["label_prompt"]) if idx[i] < 0}
        ms = {}
        for k in np.unique(lab[lab > 0]).tolist():
            sel = lg == k
            prm = idx[p_in == k]; prm = prm[prm >= 0]
            P = X[sel & okp]; P = P[::max(1, len(P) // 1500)]
            ms[k] = dict(prm=prm, vx=np.unique(R[sel & (R >= 0)]), P=P,
                         dyn=k in from_dyn or (sel.any() and app[sel].mean() >= args.dyn_share))
            if args.reid and sel.sum() >= 20:           # mean DINO feature of the mask (appearance, for re-id only)
                f = np.asarray(feats[t][fi[gv[sel]], fi[gu[sel]]], np.float32).mean(0)
                ms[k]["f"] = f / (np.linalg.norm(f) + 1e-6)
        # 2 every mask vs moving objects first: a mask on a moving object's predicted, visible points is that object
        #   whatever the change detector says (a slowly moving object hides inside its own previous place)
        cands, parts = [], []
        for k, m in ms.items():
            if not len(m["P"]):
                continue
            for o, d in dyn.items():
                if t - d["t"] > args.recent:
                    continue
                Q = seen_part(d["P"] + d["vel"] * (t - d["t"]), w2c, K, D, vox.valid)
                ov, inside = overlap(m["P"], Q, args.near, both=True)
                if ov < args.min_ov and len(Q) >= 10:      # fast motion / bad velocity: same rigid shape, shifted
                    shift = m["P"].mean(0) - Q.mean(0)     # (centroids aligned, at most --jump apart)
                    if np.linalg.norm(shift) <= args.jump:
                        ova = overlap(m["P"], Q + shift, args.near)
                        if ova >= args.min_ov_shift:
                            ov = ova; log["shift match"] += 1
                if ov >= args.min_ov:
                    cands.append((ov, k, o))
                if inside >= args.contain:
                    parts.append((inside, k, o))
        assign, used = {}, set()
        for sc, k, o in sorted(cands, reverse=True):
            if k not in assign and o not in used:
                assign[k] = o; used.add(o)
        for sc, k, o in sorted(parts, reverse=True):     # a mask lying inside a moving object's predicted points is a
            if k not in assign and o in used:            # part of it (rigid object, several SAM masks)
                assign[k] = o; log["part"] += 1
        # moving objects lying inside what another moving object was matched to this frame are the same object
        #   (e.g. one was born from a part mask, the other from the whole): merge, keeping the earlier id
        for o in [o for o in dyn if o not in used and t - dyn[o]["t"] <= args.recent]:
            Q = seen_part(dyn[o]["P"] + dyn[o]["vel"] * (t - dyn[o]["t"]), w2c, K, D, vox.valid)
            if len(Q) < 10:
                continue
            for k in [k for k in assign if assign[k] in dyn]:
                if overlap(Q, ms[k]["P"], args.near, both=True)[1] >= args.contain:
                    tgt = assign[k]
                    keep, lose = (o, tgt) if o in rid and (tgt not in rid or rid[o] < rid[tgt]) else (tgt, o)
                    for kk in [kk for kk in assign if assign[kk] == lose]:
                        assign[kk] = keep
                    used.discard(lose); used.add(keep)
                    dyn[keep] = dyn.pop(lose) if lose == tgt else dyn[keep]
                    dyn.pop(lose, None)
                    young.pop(lose, None); orphan.pop(lose, None)   # keep's origin status stays its own
                    seen[keep] = max(seen[keep], seen[lose]); log["merge moving"] += 1
                    if lose in rid and keep in rid and rid[lose] != rid[keep]:
                        alias[rid[lose]] = rid[keep]
                    if args.verbose: print(t, "merge moving", lose, "->", keep, rid.get(keep))
                    break
        # 3 remaining static masks vs static objects (Method A); with --keep also dynamic-looking masks that a static
        #   object explains well (score >= --keep: noisy depth makes false "appeared" regions)
        cands = []
        for k, m in ms.items():
            if k in assign or (m["dyn"] and not args.keep):
                continue
            pl = pv.lab[m["prm"]]; pl = pl[(pl >= 0)]
            vo = vv.lab[m["vx"]]; vo = vo[vo >= 0]
            share, inter = collections.Counter(pl.tolist()), collections.Counter(vo.tolist())
            for o in set(share) | set(inter):
                if o in dyn:
                    continue
                s_v = inter[o] / max(len(m["vx"]) + n_vis[o] - inter[o], 1)
                sc = (share[o] / len(pl) + s_v) / 2 if len(pl) else s_v
                if sc >= (args.keep if m["dyn"] else args.min_score):
                    cands.append((sc, k, o))
        for sc, k, o in sorted(cands, reverse=True):
            if k not in assign and o not in used:
                assign[k] = o; used.add(o)
                if ms[k]["dyn"]:
                    ms[k]["dyn"] = False; log["kept static"] += 1
        # 6 new objects; new dynamic masks of one frame lying inside each other are one object
        born = {}                                          # new dynamic object -> its points this frame
        for k in sorted([k for k in ms if k not in assign and len(ms[k]["P"])], key=lambda k: -len(ms[k]["P"])):
            m = ms[k]
            if m["dyn"]:
                same = [o for o, P in born.items() if overlap(m["P"], P, args.near, both=True)[1] >= args.contain]
                if same:
                    assign[k] = same[0]; log["part"] += 1
                    continue
            o = len(seen); seen.append(0); log["new dynamic" if m["dyn"] else "new static"] += 1
            if m["dyn"]:
                born[o] = m["P"]; young[o] = dict(t=t, P=m["P"]); young_t[o] = t   # origin unknown yet (pick-up):
                                                                    # P = where it was first seen moving
                if args.verbose: print(t, "new dynamic", o, len(m["P"]))
            assign[k] = o; used.add(o)
        # moving objects observed this frame whose points lie inside another's (>= --contain) are one rigid object
        #   (e.g. one took the part masks, the other the whole): merge, keeping the earlier id
        mov = {}
        for k, o in assign.items():
            if o in dyn or o in born:
                mov.setdefault(o, []).append(ms[k]["P"])
        mov = {o: np.concatenate(Ps) for o, Ps in mov.items()}
        for a in sorted(mov, key=lambda o: len(mov[o])):  # smaller first
            for b in sorted(mov, key=lambda o: -len(mov[o])):
                if a == b or a not in mov or b not in mov or len(mov[a]) > len(mov[b]):
                    continue
                if overlap(mov[a], mov[b], args.near, both=True)[1] >= args.contain:
                    keep, lose = (a, b) if a in rid and (b not in rid or rid[a] < rid[b]) else (b, a)
                    for kk in [kk for kk in assign if assign[kk] == lose]:
                        assign[kk] = keep
                    if lose in dyn and keep not in dyn:
                        dyn[keep] = dyn.pop(lose)
                    dyn.pop(lose, None); born.pop(lose, None); young.pop(lose, None); orphan.pop(lose, None)
                    seen[keep] = max(seen[keep], seen[lose]); log["merge moving"] += 1
                    if lose in rid and keep in rid and rid[lose] != rid[keep]:
                        alias[rid[lose]] = rid[keep]
                    if args.verbose: print(t, "merge moving (both seen)", lose, "->", keep, rid.get(keep))
                    mov[keep] = np.concatenate([mov[keep], mov.pop(lose)])
                    break
        # update: observations of moving objects never vote; others vote for prompts / voxels
        obs = collections.defaultdict(list)
        for k, o in assign.items():
            obs[o].append(k)
        for o, ks in obs.items():
            seen[o] += 1
            missing.pop(o, None)
            fs = [ms[k]["f"] for k in ks if "f" in ms[k]]
            if fs:
                f = np.mean(fs, 0); f /= np.linalg.norm(f) + 1e-6
                proto[o] = f if o not in proto else (lambda g: g / (np.linalg.norm(g) + 1e-6))(0.9 * proto[o] + 0.1 * f)
            if seen[o] >= args.min_frames and o not in rid:
                x = reid(o, t) if args.reid and o not in dyn and o not in born else None
                if x is not None:                         # 7 re-id: a new static object is a missing one put back
                    rid[o] = rid[x]; relabel(o, x); log["re-id static"] += 1
                    if args.verbose: print(t, "re-id static", o, "->", x, rid.get(x))
                    o = x
                else:
                    rid[o] = len(rid) + 1
            if o not in dyn and o not in born and o not in young:
                for k in ks:
                    pv.add(ms[k]["prm"], o); vv.add(ms[k]["vx"], o)
                continue
            P = np.concatenate([ms[k]["P"] for k in ks]); P = P[::max(1, len(P) // 3000)]
            c = P.mean(0)
            prev = dyn.get(o)
            vel = (c - prev["c"]) / (t - prev["t"]) if prev and t > prev["t"] else np.zeros(3)
            hist = (prev["hist"] if prev else []) + [(t, c)]
            dyn[o] = dict(P=P, t=t, c=c, vel=vel, hist=hist[-args.still_obs:])
            # 5 put-down: still for --still_obs observations (step < --still per frame) -> static, votes start now
            h = dyn[o]["hist"]
            if len(h) >= args.still_obs and all(np.linalg.norm(c1 - c0) <= args.still * (t1 - t0)
                                                for (t0, c0), (t1, c1) in zip(h, h[1:])):
                del dyn[o]; young.pop(o, None); log["put-down"] += 1
                for k in ks:
                    pv.add(ms[k]["prm"], o); vv.add(ms[k]["vx"], o)
                if args.verbose: print(t, "put-down", o, rid.get(o))
        # 4 pick-up (deferred): a young dynamic object takes the static object whose prompts died near where it was
        #   first seen moving (it left from there), within --pick_frames of its birth (prompts die only once the
        #   place is seen through, often frames after the object has visibly moved)
        dead = np.flatnonzero((death <= t) & (death > t - args.pick_frames))
        for d in [d for d in young if t - young[d]["t"] > args.pick_frames]:
            del young[d]
            x = reid(d, t) if args.reid else None          # 7 re-id: no pick-up found; a missing object it looks like
            if x is not None and x not in dyn:
                relabel(d, x); log["re-id moving"] += 1
                if args.verbose: print(t, "re-id moving", d, "->", x, rid.get(x))
            elif args.reid:
                orphan[d] = young_t[d]                    # origin unknown: may be matched when something goes missing
        if len(dead):
            tree = cKDTree(pxyz[dead])
            for d in list(young):
                hit = tree.query_ball_point(young[d]["P"][::max(1, len(young[d]["P"]) // 500)], args.pick_dist)
                near = np.unique(np.concatenate([np.array(h, int) for h in hit])) if len(hit) else np.zeros(0, int)
                near = near[pfirst[dead[near]] < young[d]["t"] - args.pick_age]   # only prompts that were at rest
                                                                                  # well before it started moving
                owners = [x for x in pv.lab[dead[near]].tolist() if x >= 0 and x not in dyn and x != d]
                if len(owners) < args.pick_min:
                    continue
                o, n = collections.Counter(owners).most_common(1)[0]
                total = int((pv.lab == o).sum())          # o's prompts, dead or alive
                if n < 0.5 * len(owners) or n < args.pick_frac * total:
                    continue
                if d not in dyn:
                    continue
                dyn[o] = dyn.pop(d)                       # d continues as o (o's id from now on)
                if d in rid and o in rid and rid[d] != rid[o]:
                    alias[rid[d]] = rid[o]
                missing.pop(o, None)
                if d in proto:
                    proto[o] = proto[d]
                seen[o] = max(seen[o], seen[d])
                if o not in rid and seen[o] >= args.min_frames:
                    rid[o] = len(rid) + 1
                del young[d]; log["pick-up"] += 1
                if args.verbose: print(t, "pick-up", d, "->", o, rid.get(o), collections.Counter(owners).most_common(3))
        newly = []
        for o, d in dyn.items():                          # beyond geometric re-acquisition: lost while moving
            if t - d["t"] == args.recent + 1 and o in rid and o not in missing:
                missing[o] = t; newly.append(o)
        for o in [o for o, d in dyn.items() if t - d["t"] > args.handoff]:
            del dyn[o]; young.pop(o, None); log["retired"] += 1
        if args.reid and len(dead):                       # static objects that left (many of their prompts died) and
            gone = collections.Counter(x for x in pv.lab[dead].tolist() if x >= 0 and x not in dyn)   # were not picked
            alive = collections.Counter(pv.lab[(death > t) & (pfirst <= t)].tolist())                 # up: missing
            for x, n in gone.items():
                if x in rid and x not in missing and n >= args.pick_min and n >= 0.3 * (n + alive[x]):
                    missing[x] = t; newly.append(x)
                    if args.verbose: print(t, "missing", x, rid.get(x), n, alive[x])
        for x in newly:                                   # 7 re-id, the other order: an object just found missing may
            c = reid(x, t, orphan) if x in missing else None   # be an orphan seen earlier that looks like it
            if c is not None:
                a, b = (x, c) if rid.get(c, 1 << 30) < rid.get(x, 1 << 30) else (c, x)   # the earlier id survives
                relabel(a, b); log["re-id orphan"] += 1
                if args.verbose: print(t, "re-id orphan", a, "->", b, rid.get(b))
        frames.append((lab, {k: rid.get(o, 0) for k, o in assign.items()}))
        states.append(sorted(rid[o] for o in dyn if o in rid))
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}/{n_fr}: {len(seen)} objects, {len(dyn)} dynamic, {dict(log)}", flush=True)

    save(run, args.tag, frames, states, {"n_instances": len(rid), "objects_created": len(seen), "events": dict(log),
                                         "params": vars(args)})
    print(f"{len(seen)} objects, {len(rid)} ids, {dict(log)}", flush=True)
    if not args.skip_inst3d:
        export_inst3d(run, args.tag)
    if alias:                                             # final scene record: every frame with what was learnt later
        final = lambda i: final(alias[i]) if i in alias else i
        save(run, f"{args.tag}_final", [(lab, {k: final(i) for k, i in a.items()}) for lab, a in frames], states,
             {"aliases": {int(k): int(final(k)) for k in alias}, "online_tag": args.tag})
        if not args.skip_inst3d:
            export_inst3d(run, f"{args.tag}_final")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="sam_on10_dyn", help="sam_points/<src> (run with --change)")
    ap.add_argument("--prompts", default="on10_dyn", help="viewer/prompts/<tag> (prompt_online.py --change)")
    ap.add_argument("--change", default="w5", help="change_detect.py tag")
    ap.add_argument("--tag", default="dyn")
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--min_score", type=float, default=0.3)
    ap.add_argument("--keep", type=float, default=0, help="a dynamic-looking mask scoring this on a static object stays that object (0 = off; for noisy depth)")
    ap.add_argument("--dyn_share", type=float, default=0.5, help="a mask is dynamic if this share of it appeared")
    ap.add_argument("--recent", type=int, default=10, help="dynamic objects seen in the last N frames are matched")
    ap.add_argument("--near", type=float, default=0.05, help="3D overlap distance (m)")
    ap.add_argument("--min_ov", type=float, default=0.3)
    ap.add_argument("--pick_frames", type=int, default=30, help="a new dynamic object may take a static object whose prompts die near it within this many frames of its birth")
    ap.add_argument("--pick_min", type=int, default=3, help="pick-up needs this many died prompts, half of them one object's")
    ap.add_argument("--pick_frac", type=float, default=0.3, help="... and at least this share of that object's prompts (independent of prompt spacing)")
    ap.add_argument("--jump", type=float, default=0.4, help="shape match: a moving object may jump this far between observations (m)")
    ap.add_argument("--min_ov_shift", type=float, default=0.5, help="shape match: overlap after aligning centroids")
    ap.add_argument("--still_obs", type=int, default=10, help="put-down: a moving object still for this many observations")
    ap.add_argument("--still", type=float, default=0.005, help="put-down: max centroid step per frame (m)")
    ap.add_argument("--pick_age", type=int, default=30, help="pick-up counts only prompts born this many frames before the dynamic object")
    ap.add_argument("--contain", type=float, default=0.8, help="a dynamic mask with this share of its points on a moving object's predicted points is a part of it")
    ap.add_argument("--pick_dist", type=float, default=0.3, help="(m)")
    ap.add_argument("--handoff", type=int, default=60, help="a dynamic object unseen this long retires; a static mask may take it until then")
    ap.add_argument("--min_frames", type=int, default=3)
    ap.add_argument("--reid", type=float, default=0, help="re-id a new object to a missing one at DINO cosine >= this (0 = off)")
    ap.add_argument("--reid_margin", type=float, default=0.05)
    ap.add_argument("--reid_window", type=int, default=900, help="missing objects older than this are not candidates")
    ap.add_argument("--feat_run", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_map")
    ap.add_argument("--feat", default="dinov3_vitl16")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--verbose", action="store_true", help="print pick-up / put-down / new dynamic events")
    ap.add_argument("--skip_inst3d", action="store_true")
    main(ap.parse_args())
