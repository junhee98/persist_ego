"""Online linking of per-frame SAM 3 masks into objects of a 4D scene: no static / dynamic state, only where each object
is now. An object either has a place (its 3D prompt + 3 cm voxel votes, Method A) or has none (it left, is carried or
was never put down); an id is in one place at a time, and only evidence that its place emptied lets it be found
elsewhere. Per frame t:
  1 place     masks vs objects with a place: Method A score (mean of prompt share and visible-voxel IoU), one-to-one,
              >= --min_score
  2 carry     remaining masks vs objects seen in the last --recent frames that are moving already or whose place this
              frame sees through (>= --vacant of their last points visible behind): last centroid within --jump,
              DINOv3 cosine >= --carry_cos; one-to-one, best cosine first. Missing in view counts as empty: its place
              is visible (surface at its last points) but no mask took it (flat objects leave no depth hole); found
              within --off of its place it is just seen there
  3 leave     an object with a place loses it (its votes are cleared) when >= --leave of its prompts died (seen through,
              prompt_online.py --change; >= 3 of them), (with --miss) when its place was visible but no mask took it
              in --miss frames in a row, or when step 2 found it off its place. A pick-up is seen before
              its place empties, so an object born within --pick_frames before an object leaves, first seen within
              --pick_dist of its place and looking like it (cosine >= --carry_cos) was that object: it is joined to it
              (the earlier id survives; past frames are relabelled in <tag>_final)
  4 re-id     remaining masks vs objects without a place (or that settled in the last --settle_window frames): DINOv3 cosine to the object's appearance >= --reid and ahead of
              the runner-up by --reid_margin; else a new object
  5 settle    an object without a place seen --still_obs times in a row with its centroid moving < --still m per frame
              gets a place there (its votes restart)
Only observations on a place vote. Output: an object gets its id when seen in --min_frames frames; merged/states.json
lists per frame the ids that must not vote into the 3D map (inst3d_map.py): observations off a place, and every
observation before the object's last place (the map shows where things are now).
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from assoc_dyn import save
from export_viewer import unproject
from sam_points import load_prompts
from sam_points_assoc import Voxels, Votes

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504


def seen_through(P, w2c, K, D, valid):
    """(points of P in view with a depth, of which seen through: the frame's surface is beyond them, of which visible:
    the surface is at them)."""
    Pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]
    u = np.round(Pc[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
    v = np.round(Pc[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
    ok = (z > 0.05) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
    ok[ok] &= valid[v[ok], u[ok]]
    d = D[v.clip(0, S - 1), u.clip(0, S - 1)]
    ok &= d > 0
    tol = 0.03 + 0.06 * z
    return int(ok.sum()), int((ok & (d > z + tol)).sum()), int((ok & (np.abs(d - z) <= tol)).sum())


def main(args):
    run = Path(args.output) / args.name
    src = run / "sam_points" / args.src
    vox = Voxels(run, args.voxel)
    n_fr = len(vox.c2w)
    gv, gu = np.mgrid[1:S:2, 1:S:2]
    pxyz, pfirst = load_prompts(run / "viewer", args.prompts)
    death = np.load(run / "viewer/prompts" / args.prompts / "death.npy")
    feats = np.load(Path(args.output) / args.feat_run / "feat3d" / args.feat / "feats.npy", mmap_mode="r")
    fi = np.arange(S) * feats.shape[1] // S
    pv, vv = Votes(), Votes()
    seen, rid, frames, offplace = [], {}, [], []
    placed = set()                                         # objects with a place
    last = {}                                              # object -> dict(t, c centroid, P points, moving)
    still = collections.defaultdict(list)                  # placeless object -> recent (t, centroid)
    proto = {}                                             # object -> appearance (DINOv3, running mean)
    place_t = {}                                           # object -> frame its current place began
    settled_t = {}                                         # object -> frame it last settled
    miss = collections.Counter()                           # object -> frames in a row its place was visible, untaken
    log = collections.Counter()
    born = {}                                              # object -> (frame, first centroid)
    alias = {}                                             # output id -> the output id it turned out to be

    def join(a, b):
        """Object a (born at a pick-up) is object b: a's state replaces b's, b's id is kept."""
        if a in rid and b in rid:
            alias[rid[a]] = rid[b]
        elif a in rid:
            rid[b] = rid[a]
        pv.lab[pv.lab == b] = -1; vv.lab[vv.lab == b] = -1
        pv.lab[pv.lab == a] = b; vv.lab[vv.lab == a] = b
        placed.discard(b)
        if a in placed:
            placed.discard(a); placed.add(b); place_t[b] = place_t[a]
        seen[b] = max(seen[b], seen[a])
        for d in (last, still, proto, settled_t):
            if a in d:
                d[b] = d.pop(a)
        born.pop(a, None); place_t.pop(a, None)
        log["joined pick-up"] += 1

    def leave(o, t, why):
        pv.lab[pv.lab == o] = -1; vv.lab[vv.lab == o] = -1
        placed.discard(o); still.pop(o, None); log[why] += 1
        if args.verbose: print(t, why, o, rid.get(o))
        home = last[o]["c"] if o in last else None
        if home is None or o not in proto:
            return
        c = sorted(((float(proto[a] @ proto[o]), a) for a, (tb, cb) in born.items()
                    if a != o and a in proto and 0 <= t - tb <= args.pick_frames
                    and np.linalg.norm(cb - home) <= args.pick_dist and a > o), reverse=True)
        if c and c[0][0] >= args.carry_cos:
            if args.verbose: print(t, "pick-up join", c[0][1], rid.get(c[0][1]), "->", o, rid.get(o), round(c[0][0], 3))
            join(c[0][1], o)

    for t in range(args.frames or n_fr):
        z = np.load(src / f"frame_{t:06d}.npz")
        lab, idx = z["label"], z["idx"]
        R = vox(t, gv, gu)
        zt = np.load(run / f"da3/results_output/frame_{t}.npz"); D, K = zt["depth"], zt["intrinsics"]
        X = unproject(D, K, vox.c2w[t])[gv, gu]; okp = vox.valid[gv, gu] & (D[gv, gu] > 0)
        w2c = np.linalg.inv(vox.c2w[t])
        vv.grow(len(vox.rows)); pv.grow(len(pxyz))
        lg = lab[gv, gu]
        vis = vv.lab[np.unique(R[R >= 0])]
        n_vis = collections.Counter(vis[vis >= 0].tolist())
        uv = z["uv"].astype(int).clip(0, S - 1)
        p_in = lab[uv[:, 1], uv[:, 0]]
        ms = {}
        for k in np.unique(lab[lab > 0]).tolist():
            sel = lg == k
            prm = idx[p_in == k]; prm = prm[prm >= 0]
            P = X[sel & okp]; P = P[::max(1, len(P) // 1500)]
            f = np.asarray(feats[t][fi[gv[sel]], fi[gu[sel]]], np.float32).mean(0) if sel.sum() >= 20 else None
            ms[k] = dict(prm=prm, vx=np.unique(R[sel & (R >= 0)]), P=P,
                         f=None if f is None else f / (np.linalg.norm(f) + 1e-6))
        # 1 place: Method A against objects with a place
        cands = []
        for k, m in ms.items():
            pl = pv.lab[m["prm"]]; pl = pl[pl >= 0]
            vo = vv.lab[m["vx"]]; vo = vo[vo >= 0]
            share, inter = collections.Counter(pl.tolist()), collections.Counter(vo.tolist())
            for o in set(share) | set(inter):
                s_v = inter[o] / max(len(m["vx"]) + n_vis[o] - inter[o], 1)
                sc = (share[o] / len(pl) + s_v) / 2 if len(pl) else s_v
                if sc >= args.min_score:
                    cands.append((sc, k, o))
        assign, used, how = {}, set(), {}
        for sc, k, o in sorted(cands, reverse=True):
            if k not in assign and o not in used:
                assign[k] = o; used.add(o); how[o] = "place"
        # missing in view: placed objects whose place is visible but no mask took them
        for o in [o for o in placed if o in rid and o in last]:
            if o in used:
                miss[o] = 0; continue
            n_in, n_thru, n_v = seen_through(last[o]["P"], w2c, K, D, vox.valid)
            if n_in >= 30 and n_v >= 0.5 * n_in:
                miss[o] += 1
        # 2 carry: recently seen objects that are moving or whose place this frame sees as empty
        cands = []
        for o, L in last.items():
            if o in used or t - L["t"] > args.recent or o not in proto:
                continue
            if not L["moving"] and not miss[o]:
                n_in, n_thru, _ = seen_through(L["P"], w2c, K, D, vox.valid)
                if n_in < 10 or n_thru < args.vacant * n_in:
                    continue
            for k, m in ms.items():
                if k in assign or m["f"] is None or not len(m["P"]):
                    continue
                if np.linalg.norm(m["P"].mean(0) - L["c"]) > args.jump:
                    continue
                c = float(m["f"] @ proto[o])
                if c >= args.carry_cos:
                    cands.append((c, k, o))
        for c, k, o in sorted(cands, reverse=True):
            if k not in assign and o not in used:
                assign[k] = o; used.add(o); how[o] = "carry"; log["carry"] += 1; miss[o] = 0
                if o in placed and np.linalg.norm(ms[k]["P"].mean(0) - last[o]["c"]) > args.off:
                    leave(o, t, "left (carried off)")
        # 3 leave: many of an object's prompts died (its place was seen through)
        dead = np.flatnonzero(death == t)
        if len(dead):
            gone = collections.Counter(x for x in pv.lab[dead].tolist() if x >= 0)
            alive = collections.Counter(pv.lab[(death > t) & (pfirst <= t)].tolist())
            for x, n in gone.items():
                if x in placed and n >= 3 and n >= args.leave * (n + alive[x]):
                    leave(x, t, "left (place seen through)")
        for o in [o for o, n in miss.items() if args.miss and n >= args.miss and o in placed]:
            miss[o] = 0; leave(o, t, "left (missing in view)")
        # 4 re-id against placeless objects, else new
        pool = [o for o in proto if o not in used and o in rid
                and (o not in placed or t - settled_t.get(o, -10 ** 6) <= args.settle_window)]
        for k in sorted([k for k in ms if k not in assign and len(ms[k]["P"])], key=lambda k: -len(ms[k]["P"])):
            m = ms[k]
            o = None
            if m["f"] is not None and pool:
                c = sorted(((float(m["f"] @ proto[x]), x) for x in pool if x not in used), reverse=True)
                if c and c[0][0] >= args.reid and (len(c) == 1 or c[0][0] - c[1][0] >= args.reid_margin):
                    o = c[0][1]; log["re-id"] += 1; how[o] = "re-id"
                    if args.verbose: print(t, "re-id", o, rid.get(o), round(c[0][0], 3))
            if o is None:
                o = len(seen); seen.append(0); log["new"] += 1; how[o] = "new"
                placed.add(o); place_t[o] = t; born[o] = (t, m["P"].mean(0))
            assign[k] = o; used.add(o)
        # update: observations on a place vote; placeless ones may settle
        obs = collections.defaultdict(list)
        for k, o in assign.items():
            obs[o].append(k)
        off = []
        for o, ks in obs.items():
            seen[o] += 1
            if seen[o] >= args.min_frames and o not in rid:
                rid[o] = len(rid) + 1
            P = np.concatenate([ms[k]["P"] for k in ks]); P = P[::max(1, len(P) // 2000)]
            c = P.mean(0) if len(P) else last.get(o, {}).get("c", np.zeros(3))
            fs = [ms[k]["f"] for k in ks if ms[k]["f"] is not None]
            if fs:
                f = np.mean(fs, 0); f /= np.linalg.norm(f) + 1e-6
                proto[o] = f if o not in proto else (lambda g: g / (np.linalg.norm(g) + 1e-6))(0.9 * proto[o] + 0.1 * f)
            if o not in placed:
                h = still[o]; h.append((t, c)); del h[:-args.still_obs]
                if len(h) == args.still_obs and all(np.linalg.norm(c1 - c0) <= args.still * (t1 - t0)
                                                    for (t0, c0), (t1, c1) in zip(h, h[1:])):
                    placed.add(o); place_t[o] = t; settled_t[o] = t; still.pop(o, None); log["settled"] += 1
                    if args.verbose: print(t, "settled", o, rid.get(o))
            if o in placed:
                for k in ks:
                    pv.add(ms[k]["prm"], o); vv.add(ms[k]["vx"], o)
            else:
                off.append(o)
            last[o] = dict(t=t, c=c, P=P, moving=o not in placed)
        for o in [o for o, (tb, _) in born.items() if t - tb > args.pick_frames]:
            del born[o]
        frames.append((lab, {k: rid.get(o, 0) for k, o in assign.items()}))
        offplace.append(off)
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}/{n_fr}: {len(seen)} objects, {len(placed)} placed, {dict(log)}", flush=True)

    # map votes: only observations on the object's last place
    states = []
    for t, off in enumerate(offplace):
        s = {rid[o] for o in off if o in rid}
        s |= {rid[o] for o in place_t if o in rid and t < place_t[o]}
        states.append(sorted(s))
    save(run, args.tag, frames, states, {"n_instances": len(rid), "objects_created": len(seen), "events": dict(log),
                                         "params": vars(args)})
    print(f"{len(seen)} objects, {len(rid)} ids, {dict(log)}", flush=True)
    if alias:                                              # final record: past frames with what was learnt later
        final = lambda i: final(alias[i]) if i in alias else i
        save(run, f"{args.tag}_final", [(lab, {k: final(i) for k, i in a.items()}) for lab, a in frames],
             [sorted({final(i) for i in s}) for s in states], {"aliases": {int(k): int(final(k)) for k in alias}, "online_tag": args.tag})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_hold")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="sam_on5_dyn_fast", help="sam_points/<src>")
    ap.add_argument("--prompts", default="on5_dyn", help="viewer/prompts/<tag> (prompt_online.py --change: death.npy)")
    ap.add_argument("--tag", default="g4d")
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--min_score", type=float, default=0.3)
    ap.add_argument("--recent", type=int, default=10, help="carry: objects seen in the last N frames")
    ap.add_argument("--vacant", type=float, default=0.7, help="carry: share of a resting object's visible last points seen through")
    ap.add_argument("--jump", type=float, default=0.5, help="carry: max centroid distance to the last observation (m)")
    ap.add_argument("--carry_cos", type=float, default=0.7)
    ap.add_argument("--leave", type=float, default=0.5, help="share of an object's prompts dead -> it left its place")
    ap.add_argument("--miss", type=int, default=5, help="frames in a row an object's visible place goes untaken -> it left (0 = off: missing only enables carry)")
    ap.add_argument("--off", type=float, default=0.15, help="carry: farther than this from its place (m) -> it left")
    ap.add_argument("--settle_window", type=int, default=30)
    ap.add_argument("--pick_frames", type=int, default=30)
    ap.add_argument("--pick_dist", type=float, default=0.5, help="(m)")
    ap.add_argument("--reid", type=float, default=0.8)
    ap.add_argument("--reid_margin", type=float, default=0.1)
    ap.add_argument("--still_obs", type=int, default=5)
    ap.add_argument("--still", type=float, default=0.03, help="settle: max centroid step per frame (m)")
    ap.add_argument("--min_frames", type=int, default=3)
    ap.add_argument("--feat_run", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_map")
    ap.add_argument("--feat", default="dinov3_vitl16")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    main(ap.parse_args())
