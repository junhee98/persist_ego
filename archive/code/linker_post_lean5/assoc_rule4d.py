"""Online id linking for a 4D scene, rule-based (no GT calibration): space first, appearance as veto and fallback.

Objects can move at any time; the linker only knows where each object was last seen. Per object it keeps
  place    its 3D prompts + 3 cm voxel votes (Boyer-Moore majority)
  track    its last observations (time, centroid, 90th-percentile radius)
  look     an appearance bank: mask-pooled SAM 3 tracker features (s2) of up to --bank views that differ (cos < --diverse)
Per frame t, all masks are decided (each mask one object; with --many several masks, pieces of one object, may be one
object's in place; follow and new are one-to-one):
  1 place     overlap with an object's place >= --min_space and appearance cos >= --veto, unless a mask off its place
              looks clearly more like it (> --residue: it moved, its place is a residue); the largest overlaps first.
              Overlap = mean of the prompt share and a voxel IoU that allows depth error: the place voxels are projected
              into the frame, those on the surface seen now (depth within --tol0 + --tol_rel x (distance the voxel was
              measured from + its distance now)) are compared with the mask in 2D (DA3 depth of one surface differs by a
              few % of the viewing distance, mostly along the viewing ray)
  2 follow    masks left vs the confirmed objects of the last frame (with --tentative also unconfirmed ones) carried here
              by optical flow (DIS; pixel
              correspondence, no motion model): a mask overlapping where an object went (IoU >= 0.5) is that object;
              the largest overlaps first
  3 new       masks left with confidence (sigmoid(object score) x predicted IoU) >= --min_conf start an object; others
              get no id; an object seen --min_frames times is confirmed (gets an id)
After the decisions:
  part        a confirmed object whose last voxels lie >= --part_in inside a larger object's mask in --part_k frames
              (evidence share >= --part_ratio, banks alike >= --part_app) reports the larger one's id, until it moves
              relative to it
  re-id       an object confirmed (seen --reid_obs and 2x --reid_obs times) continues the confirmed object last seen
              before it was born, never seen in a frame with it, whose bank its views match best (>= --reid), ahead by
              --margin of the runner-up among candidates that are not the best one's other ids (looking like it,
              >= --same_look, or seen in one frame with it while both have moved: parts carried together). When neither was ever seen moving (outside the sphere it filled when first seen), the old
              one can only be where it was: refused farther than its size + the depth tolerance
<tag>_final relabels past frames with the ids learnt later (part, re-id, and sightings before an object was
confirmed). Prompts that died (sam_points.py
--carve) lose their votes.
Writes sam31/<tag>/merged like assoc_dyn.py: per-frame id maps, and stages.json (per frame: mask -> [stage, id, conf]).
"""

import argparse
import collections
import json
import time
from pathlib import Path

import cv2
import numpy as np

from assoc_dyn import save
from export_viewer import unproject
from sam_points import load_prompts
from sam_points_assoc import Voxels, Votes

PERSIST_EGO = Path(__file__).resolve().parents[1]
from export_viewer import S


def main(args):
    run = Path(args.output) / args.name
    src = run / "sam_points" / args.src
    vox = Voxels(run, args.voxel)
    n_fr = len(vox.c2w)
    gv, gu = np.mgrid[1:S:2, 1:S:2]
    pxyz, _ = load_prompts(run / "viewer", args.prompts)
    dpath = run / "viewer/prompts" / args.prompts / "death.npy"
    pdeath = np.load(dpath) if dpath.exists() else np.full(len(pxyz), 1 << 62)
    pv, vv = Votes(), Votes()
    vcen, vdist = np.zeros((0, 3)), np.zeros(0)            # voxel centres (by row), camera distance they were measured from
    seen, rid, frames, stages, objs = [], {}, [], [], []   # objs: per frame, mask -> object (for the final record)
    alias = {}                                             # rid aliases (re-id, parts)
    bank = {}                                              # object -> appearance features
    track = collections.defaultdict(list)                  # object -> last observations [(t, centroid, extent)]
    born, last_seen, co = {}, {}, collections.defaultdict(set)   # first / last frame seen, objects seen in a frame with it
    parent, linkc, linkp, lastvx = {}, {}, {}, {}          # part -> whole, part's / whole's centroid when linked, last voxels
    ppos, pneg = collections.Counter(), collections.Counter()   # (part, whole) evidence for / against
    home, reach, moved = {}, collections.Counter(), set()  # first centroid, largest extent, objects seen away from home
    exts = collections.defaultdict(list)                   # object -> its observed extents (its size: the median)
    redirect, trk_obj, trk_joins = {}, {}, []                # joined objects; tracklet -> object; this frame's joins
    trk = {}
    if args.tracklets:
        z_ = np.load(run / f"maskgraph/{args.tracklets}_tracklets.npz")
        trk = dict(zip(zip(z_["t"].tolist(), z_["k"].tolist()), z_["tracklet"].tolist()))
    pend = collections.defaultdict(list)                   # tentative object -> its sightings' (prompts, voxels, place overlaps)

    def join(o, c):
        """o is object c: its votes, looks, state and this frame's masks go to c."""
        if o in rid:
            alias[rid[o]] = rid[c]
        redirect[o] = c
        pv.lab[pv.lab == o] = c; vv.lab[vv.lab == o] = c
        bank[c] = np.concatenate([bank[c], bank.pop(o)])[-args.bank:]
        if o in track:                                     # its current state is the new observation's
            track[c] = track.pop(o)
        last_seen[c] = last_seen[o]; co[c] |= co[o]
        reach[c] = max(reach[c], reach[o])
        rid[o] = rid[c]; seen[c] += seen[o]
        for ii, oo in assign.items():
            if oo == o:
                assign[ii] = c

    def resolve(o):
        while o in redirect:
            o = redirect[o]
        return o

    def root(o):
        seen_ = {o}
        while o in parent and parent[o] not in seen_:
            o = parent[o]; seen_.add(o)
        return o

    def place_overlap(ms, t, D, K, lab):
        """Voxel term of the place overlap, allowing depth error (see the module docstring): each visible place voxel
        paints its owner over its footprint on the 252 grid, the nearest on top; IoU from the two shares (mask pixels
        painted o, o's visible voxels whose centre falls in the mask)."""
        own = np.flatnonzero(vv.lab >= 0)
        w2c = np.linalg.inv(vox.c2w[t]); pc = vcen[own] @ w2c[:3, :3].T + w2c[:3, 3]; zz = pc[:, 2]
        u = np.round(pc[:, 0] / np.maximum(zz, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(pc[:, 1] / np.maximum(zz, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
        inn = (zz > 0.05) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
        inn[inn] &= vox.valid[v[inn], u[inn]]
        d = np.where(inn, D[v.clip(0, S - 1), u.clip(0, S - 1)], 0)
        vis_ = inn & (d > 0) & (np.abs(d - zz) <= args.tol0 + args.tol_rel * (vdist[own] + zz))   # on the surface seen now
        lv = vv.lab[own[vis_]]
        nv = dict(zip(*np.unique(lv, return_counts=True)))
        lg_ = lab[gv, gu]; uu, vq, zv = u[vis_] // 2, v[vis_] // 2, zz[vis_]
        ordr = np.argsort(-zv); uu, vq, zv, lo = uu[ordr], vq[ordr], zv[ordr], lv[ordr]
        rad = np.minimum(np.round(args.voxel / 2 * K[0, 0] / 2 / zv).astype(int), 4)
        paint = np.full(lg_.shape, -1, np.int64); H_ = lg_.shape[0]
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                sel = rad >= max(abs(dy), abs(dx))
                paint[(vq[sel] + dy).clip(0, H_ - 1), (uu[sel] + dx).clip(0, H_ - 1)] = lo[sel]
        a_, b_ = collections.Counter(), collections.Counter()
        okm = (lg_ > 0) & (paint >= 0)
        for (k_, o_), n_ in zip(*np.unique(np.stack([lg_[okm], paint[okm]], 1), axis=0, return_counts=True)):
            a_[k_, o_] += n_
        km = lg_[vq, uu]
        for (k_, o_), n_ in zip(*np.unique(np.stack([km[km > 0], lo[km > 0]], 1), axis=0, return_counts=True)):
            b_[k_, o_] += n_
        area = np.bincount(lg_.ravel(), minlength=int(lg_.max()) + 1)
        for m in ms:
            sv = {}
            for (k_, o_), n_ in a_.items():
                if k_ == m["k"]:
                    a, b = n_ / area[k_], b_[k_, o_] / nv[o_]
                    sv[o_] = a * b / (a + b - a * b) if a > 0 and b > 0 else 0.0
            m["sp"] = {o_: (m["psh"][o_] / m["npl"] + sv.get(o_, 0.0)) / 2 if m["npl"] else sv.get(o_, 0.0)
                       for o_ in set(m["psh"]) | set(sv)}

    log, tm = collections.Counter(), collections.Counter()
    prev = None                                            # the last frame: (gray image, object of each pixel, -1: none)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    yy, xx = np.mgrid[0:S, 0:S]
    for t in range(args.frames or n_fr):
        t0 = time.time()
        z = np.load(src / f"frame_{t:06d}.npz")
        lab, idx = z["label"], z["idx"]
        R = vox(t, gv, gu)
        zt = np.load(run / f"da3/results_output/frame_{t}.npz")
        D, K = zt["depth"], zt["intrinsics"]
        vv.grow(len(vox.rows)); pv.grow(len(pxyz))
        if len(vox.rows) > len(vcen):                     # centres of new voxels
            nc = np.zeros((len(vox.rows) - len(vcen), 3)); r = R[R >= len(vcen)]; x = vox.xyz[R >= len(vcen)]
            nc[r - len(vcen)] = x
            vcen = np.concatenate([vcen, nc]); vdist = np.concatenate([vdist, np.linalg.norm(nc - vox.c2w[t][:3, 3], axis=1)])
        dead = np.flatnonzero(pdeath == t)                 # dead prompts lose their votes
        if len(dead):
            pv.lab[dead] = -1; pv.conf[dead] = 0
        tm["load"] += time.time() - t0; t0 = time.time()
        # the last frame's objects carried here by optical flow (backward flow: where each pixel was)
        img = cv2.resize(cv2.imread(str(run / f"frames/{t:06d}.jpg"), cv2.IMREAD_GRAYSCALE), (S, S), interpolation=cv2.INTER_AREA)
        wn, wa, warped, warp = {}, {}, [], None                      # (mask label, object) -> pixels in common; object -> carried pixels
        if prev is not None:
            fl = dis.calc(img, prev[0], None)
            pu = np.round(xx + fl[..., 0]).astype(int); pq = np.round(yy + fl[..., 1]).astype(int)
            inside = (pu >= 0) & (pu < S) & (pq >= 0) & (pq < S)
            warp = np.where(inside, prev[1][pq.clip(0, S - 1), pu.clip(0, S - 1)], -1)
            on = warp >= 0
            wa = dict(zip(*np.unique(warp[on], return_counts=True)))
            both = on & (lab > 0)
            for (k_, o_), n_ in zip(*np.unique(np.stack([lab[both].astype(np.int64), warp[both]], 1), axis=0, return_counts=True)):
                wn[int(k_), int(o_)] = int(n_)
            warped = sorted(int(o_) for o_ in wa)
        X = unproject(D, K, vox.c2w[t])[gv, gu]
        okp = vox.valid[gv, gu] & (D[gv, gu] > 0)
        larea = np.bincount(lab.ravel())
        iou = lambda k_, o_: wn.get((k_, o_), 0) / (larea[k_] + wa[o_] - wn.get((k_, o_), 0)) if (k_, o_) in wn else 0.0
        # masks
        lg = lab[gv, gu]
        uv = z["uv"].astype(int).clip(0, S - 1)
        p_in = lab[uv[:, 1], uv[:, 0]]
        nk = len(z["label_prompt"])
        conf = 1 / (1 + np.exp(-z["objscore"].astype(np.float64))) * z["q"] if nk else []
        feat = z["s2"].astype(np.float32) if nk else []
        ms = []
        for k in range(nk):
            sel = lg == k + 1
            P = X[sel & okp]                               # < 5 points (sparse depth): 2D only (prompts, follow)
            prm = idx[p_in == k + 1]; prm = prm[prm >= 0]
            pl = pv.lab[prm]; pl = pl[pl >= 0]
            cen = np.median(P, 0) if len(P) >= 5 else None
            ms.append(dict(k=k + 1, prm=prm, vx=np.unique(R[sel & (R >= 0)]), c=float(conf[k]),
                           f=feat[k] / (np.linalg.norm(feat[k]) + 1e-6), cen=cen,
                           ext=float(np.percentile(np.linalg.norm(P - cen, axis=1), 90)) if cen is not None else None,
                           psh=collections.Counter(pl.tolist()), npl=len(pl), sp={}))
        app = lambda m, o: float((bank[o] @ m["f"]).max()) if o in bank else 0.0
        assign, used, stage = {}, set(), {}
        # 1 place
        if ms:
            place_overlap(ms, t, D, K, lab)
        cands = [(s, i, o) for i, m in enumerate(ms) for o, s in m["sp"].items() if s >= args.min_space and app(m, o) >= args.veto]
        if args.residue and cands:                         # one object is in one place: a mask elsewhere (off o's place)
            F = np.stack([m["f"] for m in ms])             #   looking clearly more like o -> o moved; its place is a residue
            look = {o: (F @ bank[o].T).max(1) for o in {o for _, _, o in cands} if o in bank}
            cands = [(s, i, o) for s, i, o in cands if o not in look or not any(
                j != i and ms[j]["sp"].get(o, 0) < args.min_space and look[o][j] > look[o][i] + args.residue for j in range(len(ms)))]
        for s, i, o in sorted(cands, reverse=True):        # --many: several masks (pieces) may be one object's
            if i not in assign and (args.many or o not in used):
                assign[i] = o; used.add(o); log["place"] += 1; stage[i] = "place"
        if trk:                                            # 1b tracklet (maskgraph.py --stage 1: masks of nearby frames
            for i, m in enumerate(ms):                     #   sharing their MPS points): a mask place left whose tracklet
                T = trk.get((t, m["k"])); m["trk"] = T     #   has an object is that object (pieces included); if that
                if i in assign and T in trk_obj and resolve(trk_obj[T]) != assign[i] and resolve(trk_obj[T]) not in rid:
                    trk_joins.append((resolve(trk_obj[T]), assign[i]))   # placed: the tracklet's tentative object is this one
                if i not in assign and T is not None and T in trk_obj:         #   object is not confirmed and the mask sits on a confirmed
                    o = resolve(trk_obj[T])                #   object's place (and looks like it), it is that object
                    assign[i] = o; used.add(o); log["tracklet"] += 1; stage[i] = "tracklet"
                    if o not in rid:
                        c = max(((sc, c_) for c_, sc in m["sp"].items() if c_ in rid and sc >= args.min_space and app(m, c_) >= args.veto), default=None)
                        if c is not None:
                            trk_joins.append((o, c[1]))
        # 2 follow: where the last frame's objects went
        cam = vox.c2w[t][:3, 3]
        cands = [(-iou(m["k"], o), i, o) for i, m in enumerate(ms) if i not in assign for o in warped
                 if o not in used and (o in rid or args.tentative) and iou(m["k"], o) >= 0.5]
        for _, i, o in sorted(cands):
            if i not in assign and o not in used:
                assign[i] = o; used.add(o); log["follow"] += 1; stage[i] = "follow"
        # 3 new
        for i, m in enumerate(ms):
            if i in assign:
                continue
            if m["c"] >= args.min_conf and m["cen"] is not None:   # an object starts where it is seen in 3D
                o = len(seen); seen.append(0); assign[i] = o; log["new"] += 1; stage[i] = "new"
            else:
                log["no id"] += 1
        tm["decide"] += time.time() - t0; t0 = time.time()
        # part of a larger object (--part_k): a confirmed object B whose last-seen voxels, visible now, lie >= --part_in
        #   inside the mask of a larger confirmed object A is evidence B is part of A; A seen while B's visible voxels
        #   lie < 0.3 inside it is evidence against. B then reports A's id (its own track is kept) until it moves
        #   relative to A.
        if args.part_k:
            ownr = np.full(len(vox.rows), -1, np.int64); ext_now = {}
            for i, o in assign.items():
                if o in rid and ms[i]["cen"] is not None:
                    ownr[ms[i]["vx"]] = o; ext_now[o] = max(ext_now.get(o, 0.0), ms[i]["ext"])
            Rv = np.unique(R[R >= 0])
            for b in [b for b in lastvx if b in rid and b in track]:
                vb = lastvx[b][np.isin(lastvx[b], Rv, assume_unique=True)]
                if len(vb) < args.part_min:
                    continue
                cnt = collections.Counter(ownr[vb].tolist())
                for a_, ea in ext_now.items():
                    if a_ == b or rid[a_] == rid[b] or ea <= track[b][-1][2] or ea > args.part_max:   # not walls / floors
                        continue
                    s_ = cnt[a_] / len(vb)
                    if s_ >= args.part_in:
                        ppos[b, a_] += 1
                    elif s_ < 0.3 and (b, a_) in ppos:
                        pneg[b, a_] += 1
                    k_ = ppos[b, a_]
                    if (b not in parent and k_ >= args.part_k and k_ / (k_ + pneg[b, a_]) >= args.part_ratio
                            and root(a_) != b and b in bank and a_ in bank
                            and float((bank[b] @ bank[a_].T).max(1).mean()) >= args.part_app):   # a part looks like its whole
                        parent[b] = a_; linkc[b] = track[b][-1][1]; log["part link"] += 1
            for b in parent:
                linkp.setdefault(b, track[root(b)][-1][1] if root(b) in track else None)
            for i, o in assign.items():                    # a part that moved relative to its whole is its own object again
                if o in parent and ms[i]["cen"] is not None:
                    w_ = root(o)
                    rel = ms[i]["cen"] - linkc[o] - ((track[w_][-1][1] - linkp[o]) if w_ in track and linkp.get(o) is not None else 0)
                    if np.linalg.norm(rel) > 2 * (args.tol0 + args.tol_rel * np.linalg.norm(linkc[o] - cam)):
                        p_ = parent.pop(o); ppos.pop((o, p_), None); pneg.pop((o, p_), None); linkp.pop(o, None)
                        log["part cut"] += 1
        # update memories
        now = set(assign.values())
        for o in now:
            born.setdefault(o, t); last_seen[o] = t; co[o] |= now - {o}
        joins = []
        for i, o in assign.items():
            m = ms[i]
            if args.tentative and o not in rid:            # not confirmed: no votes yet, its evidence is kept aside
                pend[o].append((m["prm"], m["vx"], {c_: sc for c_, sc in m["sp"].items() if c_ in rid}))
            else:
                pv.add(m["prm"], o); vv.add(m["vx"], o)
            seen[o] += 1
            if seen[o] >= args.min_frames and o not in rid:
                if args.tentative:                         # confirmed: its sightings on a confirmed object's place (mean
                    ev = collections.Counter()             #   overlap >= --join, looking alike) make it that object, otherwise new
                    for _, _, sp_ in pend[o]:
                        ev.update(sp_)
                    c = max(ev, key=ev.get) if ev else None
                    into = c is not None and ev[c] / len(pend[o]) >= args.join and (args.many or c not in now) and c in bank \
                        and o in bank and float((bank[o] @ bank[c].T).max()) >= args.veto
                    if into:
                        joins.append((o, c))
                    else:
                        rid[o] = len(rid) + 1
                    for prm_, vx_, _ in pend.pop(o):
                        pv.add(prm_, c if into else o); vv.add(vx_, c if into else o)
                else:
                    rid[o] = len(rid) + 1
            if m["cen"] is not None:                       # where it is: only when seen in 3D
                lastvx[o] = m["vx"]
                track[o] = (track[o] + [(t, m["cen"], m["ext"])])[-3:]
                home.setdefault(o, m["cen"]); reach[o] = max(reach[o], m["ext"]); exts[o].append(m["ext"])
                if np.linalg.norm(m["cen"] - home[o]) > reach[o] + args.tol0 + args.tol_rel * np.linalg.norm(m["cen"] - cam):
                    moved.add(o)                           # seen outside the sphere it filled at first: it moves
            if o not in bank:
                bank[o] = m["f"][None]
            elif m["c"] >= args.min_conf and (bank[o] @ m["f"]).max() < args.diverse:
                bank[o] = np.concatenate([bank[o], m["f"][None]])[-args.bank:]
        for o, c in joins:
            join(o, c); log["confirmed into an object"] += 1
        for o, c in dict(trk_joins).items():               # a tracklet's tentative object joins the confirmed one
            o, c = resolve(o), resolve(c)
            if o != c and o not in rid and o in seen and c in bank and o in bank:
                join(o, c); log["tracklet into an object"] += 1
        trk_joins.clear()
        for i, o in assign.items():                        # tracklets keep the object their first decided mask got
            T = ms[i].get("trk")
            if T is not None and T not in trk_obj:
                trk_obj[T] = o
        # track-level re-id (see the module docstring); the new object then continues the older one
        for o in [o for o in now if o in rid and seen[o] in (args.reid_obs, 2 * args.reid_obs) and o in bank]:
            cands = [c_ for c_ in bank if c_ != o and c_ in rid and rid[c_] != rid[o] and last_seen.get(c_, t) < born[o] and c_ not in co[o]]
            if not cands:
                continue
            sc = np.array([float((bank[o] @ bank[c_].T).max(1).mean()) for c_ in cands])
            b0 = int(np.argmax(sc))                        # runner-up: the best that does not look like the best itself
            other = [sc[j] for j in range(len(cands)) if j != b0
                     and float((bank[cands[b0]] @ bank[cands[j]].T).max(1).mean()) < args.same_look
                     and not (cands[j] in co[cands[b0]] and cands[j] in moved and cands[b0] in moved)]   # moved together: its parts
            if sc[b0] < args.reid or (other and sc[b0] - max(other) < args.margin):
                continue
            c = cands[b0]
            if c not in moved and o not in moved and c in track and np.linalg.norm(track[o][-1][1] - track[c][-1][1]) > (
                    reach[c] + args.tol0 + args.tol_rel * np.linalg.norm(track[o][-1][1] - cam)):
                log["re-id refused (never moved)"] += 1    # neither ever seen moving: the old one can only be where it was
                continue
            log["re-id"] += 1
            if o in moved or (o in track and (c not in home or np.linalg.norm(track[o][-1][1] - home[c]) > reach[c])):
                moved.add(c)                               # found away from where it was: it moves
            join(o, c)
        om = np.full((S, S), -1, np.int64)                 # this frame's objects, for the next frame's flow
        for i, o in assign.items():
            om[lab == ms[i]["k"]] = o
        prev = (img, om)
        frames.append((lab, {ms[i]["k"]: rid.get(root(o), 0) for i, o in assign.items()}))
        objs.append({ms[i]["k"]: o for i, o in assign.items()})
        stages.append({ms[i]["k"]: [stage.get(i, "?"), rid.get(root(o), 0), float(ms[i]["c"])] for i, o in assign.items()})
        tm["update"] += time.time() - t0
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}/{n_fr}: {len(seen)} objects, {len(rid)} ids, {dict(log)} | s/frame "
                  + " ".join(f"{k} {v / (t + 1):.3f}" for k, v in tm.items()), flush=True)
    save(run, args.tag, frames, [[] for _ in frames], {"n_instances": len(rid), "objects_created": len(seen),
                                                       "moved_ids": sorted({int(rid[o]) for o in moved if o in rid and np.median(exts[o]) <= args.part_max}),   # objects, not walls
                                                       "events": dict(log), "params": vars(args),
                                                       "sec_per_frame": {k: v / len(frames) for k, v in tm.items()}})
    for c in parent:                                       # parts report their whole in the final record too
        if rid.get(c) and rid.get(root(c)) and rid[c] != rid[root(c)]:
            alias.setdefault(rid[c], rid[root(c)])
    if True:                                               # final record: past frames with what was learnt later (re-ids,
        def final(i):                                      #   parts, re-ids; sightings before an object was confirmed)
            vis = {i}
            while i in alias and alias[i] not in vis:
                i = alias[i]; vis.add(i)
            return i
        save(run, f"{args.tag}_final", [(lab, {k: final(i or rid.get(root(ob[k]), 0)) for k, i in a.items()}) for (lab, a), ob in zip(frames, objs)],
             [[] for _ in frames], {"aliases": {int(k): int(final(k)) for k in alias}, "online_tag": args.tag,
                                    "moved_ids": sorted({int(final(rid[o])) for o in moved if o in rid and np.median(exts[o]) <= args.part_max})})
    json.dump(stages, open(run / "sam31" / args.tag / "merged/stages.json", "w"))
    print(f"{len(seen)} objects, {len(rid)} ids, {dict(log)} | s/frame " + " ".join(f"{k} {v / len(frames):.3f}" for k, v in tm.items()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run directory under --output")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="sam_v3f", help="sam_points/<src> (sam_points.py --save_emb --flow_prompts)")
    ap.add_argument("--prompts", default="v3f")
    ap.add_argument("--tag", default="lean5")
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--frames", type=int, default=0, help="first N frames only (0 = all)")
    ap.add_argument("--tracklets", default="", help="maskgraph.py --stage 1 tag: masks of one short-range tracklet are one object")
    # 1 place
    ap.add_argument("--many", type=int, default=1, help="place: a mask may join an object another mask of this frame already took (pieces of one object)")
    ap.add_argument("--min_space", type=float, default=0.3, help="place overlap needed")
    ap.add_argument("--veto", type=float, default=0.65, help="place match needs appearance cos >= this")
    ap.add_argument("--residue", type=float, default=0.05, help="place match refused if a mask off the object's place looks this much more like it (0 = off)")
    ap.add_argument("--tol0", type=float, default=0.03, help="depth error allowed: base (m)")
    ap.add_argument("--tol_rel", type=float, default=0.04, help="depth error allowed per metre of camera distance")
    # 3 new
    ap.add_argument("--tentative", type=int, default=0, help="objects not yet confirmed are followed but leave no votes; at confirmation they join the confirmed object whose place their sightings overlapped")
    ap.add_argument("--join", type=float, default=0.1, help="--tentative: mean place overlap of its sightings with a confirmed object to become that object")
    ap.add_argument("--min_conf", type=float, default=0.8, help="confidence a mask needs to start an object (and to add to a bank)")
    ap.add_argument("--min_frames", type=int, default=3, help="sightings before an object is confirmed")
    ap.add_argument("--bank", type=int, default=16)
    ap.add_argument("--diverse", type=float, default=0.9)
    # after the decisions
    ap.add_argument("--part_k", type=int, default=3, help="part link: frames of evidence (0 = off)")
    ap.add_argument("--part_in", type=float, default=0.7, help="part link: share of the part's visible voxels inside the whole's mask")
    ap.add_argument("--part_ratio", type=float, default=0.6, help="part link: share of evidence for (vs whole seen without it)")
    ap.add_argument("--part_max", type=float, default=1.0, help="part link: the whole's size (90th-percentile radius, m) at most this")
    ap.add_argument("--part_app", type=float, default=0.7, help="part link: appearance of the part vs the whole (mean best cos of banks)")
    ap.add_argument("--part_min", type=int, default=5, help="part link: visible voxels needed")
    ap.add_argument("--reid", type=float, default=0.65, help="re-id floor (> 1 disables re-id)")
    ap.add_argument("--margin", type=float, default=0.1, help="re-id: lead over the runner-up")
    ap.add_argument("--same_look", type=float, default=0.8, help="re-id: candidates looking this like the best are its other ids, not runner-ups")
    ap.add_argument("--reid_obs", type=int, default=3, help="re-id: tried when an object has been seen this many (and twice as many) times")
    main(ap.parse_args())
