"""Moved objects on the global map (GT depth): when an object is picked up its map points leave the map, the object is
followed through the frames by its DINOv3 appearance, and where it is put down its points go back into the map.
The rest is map_fuse.py's map, built without the moving pixels and the followed objects (no trail); with --inst_match n
its per-instance 3D matching (map_fuse.py --inst_match) too.

Per frame t (depth, GT pose, merged id map of --ids, DINOv3 patch features of --feat), after map_fuse's compare:
  moving    pixels in space an earlier frame (t - 3, t - 10) saw through (free-space test), opened 3x3
  regions   the SAM masks (merged ids, >= 400 px) and the moving components (>= --min_area px); per region its centre
            (median point), share of pixels the map does not explain (empty / front / moving: "unexplained") and DINOv3
            feature (mean of the patches it covers); every SAM mask adds its feature to its id's prototype
  pick-up   start = instance + depth diff: a moving component next to a parked object or a map instance (>= 100 points
            within 10 cm; voted label, <= --max_obj points, < 2 m wide). Its points leave the map (the moving part, maybe the
            hand, is followed but not learnt); tentative until its
            rest place is seen empty (its points there seen through, < 50% agree) and it was followed --confirm m away,
            put back otherwise (30 frames, or unseen 5 frames).
            Out of view pick-up: a moving component (>= 3000 px) whose feature matches an instance prototype >= --reid
            in 3 frames running (that instance's points leave the map; confirmed at once)
  follow    link = DINOv3: per object, the unexplained (>= 50%) regions near it (or SAM masks at >= --sure: a thin object
            against a wall is within the map's depth tolerance) (centre within 0.6 m + 0.3 m per unseen
            frame, <= 3 m, of its last centre or of that centre carried with the camera; seen last frame: >= 1/4 of its area then)
            scored by the best cosine to its
            feature bank (prototype + last 20 followed features); the best >= --link is the object at t, with the regions
            covered >= 50% by it that also pass; greedy over objects. Unseen --lost frames: lost, then searched in every
            unexplained region (>= 1500 px) at >= --reid
  put-down  end = instance + depth diff: followed with < 10% moving pixels and the centre still (< 3 cm per frame) for
            --still frames, or unseen 3 frames after 2 such frames: the region's points of the last frame it was followed
            go into the map with the object's id, the object is parked there
  the map adds no points on the moving pixels, the followed regions and the unexplained points within 10 cm of them
            or, while tentative, of the object's points where it was picked up

Writes output/<out>/ as map_fuse.py (the static map without the objects' points, viewer/inst3d/<ids> its voted ids,
viewer/sam31 linked to --name's 2D overlays), dynamic_ids/%06d.png (followed object
id per pixel, for eval_move.py), objects.json (episodes) and viewer/dynamic/<tag>.json + <tag>/obj_<id>.xyz / .rgb (per object
point blocks: rest, each followed frame, put down; the block shown at each frame).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

from export_sam31_viewer import color
from export_viewer import cloud_mask, load_valid_mask, unproject, voxel_select
from map_fuse import PointMap, link, write_inst3d

PERSIST_EGO = Path(__file__).resolve().parents[1]
GAPS = (3, 10)


def project(X, c2w, K):
    w2c = np.linalg.inv(c2w)
    P = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = np.maximum(P[:, 2], 1e-6)
    return P[:, 0] / z * K[0, 0] + K[0, 2], P[:, 1] / z * K[1, 1] + K[1, 2], P[:, 2]


def free_space(Dt, Dp, K, ct, cp, keep, tol):
    """Pixels of t lying where p saw past them (3x3 min of p's depth beyond the point + tol)."""
    H, W = Dt.shape
    u, v, z = project(unproject(Dt, K, ct).reshape(-1, 3), cp, K)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = keep.ravel() & (z > 0.05) & (ui >= 0) & (vi >= 0) & (ui < W) & (vi < H)
    dmin = cv2.erode(np.where(Dp > 0, Dp, 0).astype(np.float32), np.ones((3, 3), np.uint8))
    return (ok & (dmin[np.where(ok, vi, 0), np.where(ok, ui, 0)] > z + tol[0] * z + tol[1])).reshape(H, W)


class Obj:
    def __init__(self, oid, t):
        self.id, self.first = oid, t
        self.state, self.cool, self.unseen, self.still = "parked", -1, 0, 0
        self.blocks, self.colors, self.show, self.episodes, self.bank, self.all_idx = [], [], {}, [], [], []

    def place(self, idx, X, rgb, frm, cams):
        """The object's points in the map (global indices, world coordinates) and their normals (local PCA, towards the
        camera that added the point); shown as a new block while parked."""
        self.idx, self.X = idx, X
        _, nb = cKDTree(X).query(X, k=min(16, len(X)))
        Q = X[nb] - X[nb].mean(1, keepdims=True)
        self.N = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))[1][:, :, 0]
        self.N *= np.sign(((cams[frm] - X) * self.N).sum(1))[:, None]
        self.centre = np.median(X, 0)
        self.all_idx.append(idx)
        self.blocks.append(X.astype(np.float32)); self.colors.append(rgb.astype(np.uint8))
        self.static_block = len(self.blocks) - 1

    def vacancy(self, D, K, c2w, valid, tol):
        """Where it lies in the map, seen from c2w: (agreeing / (agreeing + seen through), agreeing + seen through);
        points facing the camera only."""
        u, v, z = project(self.X, c2w, K)
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        H, W = D.shape
        ok = (z > 0.05) & (ui >= 0) & (vi >= 0) & (ui < W) & (vi < H) & (((c2w[:3, 3] - self.X) * self.N).sum(1) > 0)
        ok[ok] &= valid[vi[ok], ui[ok]]
        d = np.where(ok, D[np.where(ok, vi, 0), np.where(ok, ui, 0)], 0)
        tt = tol[0] * z + tol[1]
        agree, through = (ok & (np.abs(d - z) <= tt)).sum(), (ok & (d > z + tt)).sum()
        return agree / max(agree + through, 1), int(agree + through)


def instance_points(pm, L, near, max_obj):
    """Alive map points of label L within 1.5 m of near (None: of their median), if 100..max_obj of them and < 2 m wide."""
    idx = np.flatnonzero(pm.alive[:pm.N].cpu().numpy() & (pm.labels.lab[:pm.N] == L))
    if not len(idx):
        return None
    X = pm.xyz_g[torch.from_numpy(idx).to(pm.dev)].cpu().numpy().astype(np.float64)
    keep = np.linalg.norm(X - (np.median(X, 0) if near is None else near), axis=1) < 1.5
    idx, X = idx[keep], X[keep]
    if not 100 <= len(X) <= max_obj or (np.percentile(X, 98, 0) - np.percentile(X, 2, 0)).max() > 2.0:
        return None
    return idx, X


def insert(pm, t, P, rgb, lab, cam):
    """Points P (one per map voxel) into the map as frame t's (seen from cam), labelled lab; their global indices."""
    sel = voxel_select(P, pm.voxel)
    P = P[sel].astype(np.float32)
    pm.xyz.append(P); pm.rgb.append(rgb[sel]); pm.frm.append(np.full(len(P), t, np.int32))
    pm.xyz_g[pm.N:pm.N + len(P)] = torch.from_numpy(P).to(pm.dev)
    pm.alive[pm.N:pm.N + len(P)] = True
    pm.w[pm.N:pm.N + len(P)] = torch.from_numpy(1 / np.maximum(np.linalg.norm(P - cam, axis=1), 0.1) ** 2).to(pm.dev)
    pm.N += len(P)
    pm.labels.add_points(np.full(len(P), lab))
    return np.arange(pm.N - len(P), pm.N)


def nearest_label(pm, P):
    """Voted label with the most alive map points within 10 cm of P (>= 100 of them), else 0."""
    lo, hi = torch.from_numpy(P.min(0) - 0.1).to(pm.dev), torch.from_numpy(P.max(0) + 0.1).to(pm.dev)
    x = pm.xyz_g[:pm.N]
    cand = torch.nonzero(pm.alive[:pm.N] & ((x >= lo) & (x <= hi)).all(1))[:, 0].cpu().numpy()
    if not len(cand):
        return 0
    near = cand[np.isfinite(cKDTree(P).query(x[cand].cpu().numpy(), distance_upper_bound=0.1, workers=-1)[0])]
    lab = pm.labels.lab[near]
    L, cnt = np.unique(lab[lab > 0], return_counts=True)
    return int(L[cnt.argmax()]) if len(L) and cnt.max() >= 100 else 0


def main(args):
    src, out = Path(args.output) / args.name, Path(args.output) / args.out
    for d in ("frames", "da3", "valid_mask.png", "viewer/images", "viewer/depth", "viewer/depth_ds.bin", "viewer/sam31"):
        link(out / d, src / d)
    V = out / "viewer"
    (out / "dynamic_ids").mkdir(parents=True, exist_ok=True)
    smeta = json.load(open(src / "viewer/meta.json"))
    cf = smeta["cloud_filter"]
    c2w = np.loadtxt(src / "da3/camera_poses.txt").reshape(-1, 4, 4)
    cams = c2w[:, :3, 3]
    n = len(c2w)
    valid = load_valid_mask(src / "valid_mask.png", 504, 504)
    H = W = 504
    tol = (args.tol_rel, args.tol_abs)
    F = np.load(src / f"feat3d/{args.feat}/feats.npy", mmap_mode="r")
    G = F.shape[1]
    pm = PointMap(0.02, 0.05, 0.05, 2, labels=True, inst_match=args.inst_match)
    objs, cache, protos, reid_run = [], {}, {}, {}
    k3 = np.ones((3, 3), np.uint8)
    for t in range(n):
        z = np.load(src / f"da3/results_output/frame_{t}.npz")
        D, K, img = z["depth"], z["intrinsics"], z["image"]
        cache[t] = D
        cache.pop(t - max(GAPS) - 1, None)
        keep = cloud_mask(D, z["conf"], valid, cf["conf_coef"], cf["max_depth"])
        ids = np.array(Image.open(src / f"sam31/{args.ids}/merged/ids/{t:06d}.png").resize((W, H), Image.NEAREST)).astype(np.int64)
        cls, _ = pm.compare(D, K, c2w[t], keep, ids)
        moving = np.zeros((H, W), bool)
        for g in GAPS:
            if t - g >= 0:
                moving |= free_space(D, cache[t - g], K, c2w[t], c2w[t - g], keep, tol)
        moving = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_OPEN, k3).astype(bool)
        Xf = unproject(D, K, c2w[t])
        un = keep & ((cls == pm.EMPTY) | (cls == pm.FRONT) | moving)
        ft = F[t].astype(np.float32)

        def feat(mk):
            cov = cv2.resize(mk.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA)
            w = np.where(cov >= 0.25, cov, 0)
            if w.sum() < 1:
                return None
            v = (w[..., None] * ft).sum((0, 1))
            return v / np.linalg.norm(v)

        regs = []
        for i in np.unique(ids[ids > 0]):
            mk = (ids == i) & keep
            if mk.sum() < 400 or (fv := feat(mk)) is None:
                continue
            regs.append({"mask": mk, "feat": fv, "kind": "sam", "area": int(mk.sum()), "un": float(un[mk].mean()),
                         "centre": np.median(Xf[mk], 0), "used": False})
            protos[int(i)] = protos.get(int(i), 0) + fv
        nc, comp, st, _ = cv2.connectedComponentsWithStats(moving.astype(np.uint8))
        for c in range(1, nc):
            mk = comp == c
            if st[c, cv2.CC_STAT_AREA] >= args.min_area and (fv := feat(mk)) is not None:
                regs.append({"mask": mk, "feat": fv, "kind": "moving", "area": int(mk.sum()), "un": float(un[mk].mean()),
                             "centre": np.median(Xf[mk], 0), "used": False})
        foot = np.zeros((H, W), bool)
        dynid = np.zeros((H, W), np.uint16)

        def bank(o):
            return np.stack(o.bank[-20:] + [o.proto])

        def follow(o, mk, learn=True):
            P = Xf[mk & keep]
            c = np.median(P, 0)
            step = np.linalg.norm(c - o.centre)
            o.centre, o.unseen, o.area = c, 0, int(mk.sum())
            if learn:
                o.bank.append(feat(mk))
            sel = voxel_select(P, 0.02)
            o.blocks.append(P[sel].astype(np.float32)); o.colors.append(img[mk & keep][sel])
            o.show[t] = len(o.blocks) - 1
            o.still = o.still + 1 if moving[mk].mean() < 0.1 and step < 0.03 else 0
            o.last = (Xf[mk & un], img[mk & un])                    # its points if it is put down here
            foot[mk] = True
            dynid[mk] = o.id

        # follow: DINOv3 link of every followed object to this frame's regions
        cands = []
        for o in objs:
            if o.state == "parked":
                continue
            carry = c2w[t][:3, :3] @ np.linalg.inv(c2w[t - 1])[:3, :3] @ o.centre + (c2w[t] @ np.linalg.inv(c2w[t - 1]))[:3, 3]
            gate = min(0.6 + 0.3 * o.unseen, 3.0)
            B = bank(o)
            for k, r in enumerate(regs):
                if r["un"] < 0.5 and not (r["kind"] == "sam" and (B @ r["feat"]).max() >= args.sure):
                    continue
                if o.state == "lost":
                    if r["area"] < 1500 or (s := float((B @ r["feat"]).max())) < args.reid:
                        continue
                elif min(np.linalg.norm(r["centre"] - o.centre), np.linalg.norm(r["centre"] - carry)) > gate \
                        or (not o.unseen and r["area"] < 0.25 * o.area) or (s := float((B @ r["feat"]).max())) < args.link:
                    continue
                cands.append((s, k, o))
        done = set()
        for s, k, o in sorted(cands, key=lambda x: -x[0]):
            if o.id in done or regs[k]["used"]:
                continue
            done.add(o.id)
            mk = regs[k]["mask"].copy()
            regs[k]["used"] = True
            B = bank(o)
            for r in regs:
                if not r["used"] and r["un"] >= 0.5 and (r["mask"] & mk).sum() >= 0.5 * r["area"] and (B @ r["feat"]).max() >= args.link:
                    mk |= r["mask"]; r["used"] = True
            if o.state == "lost":
                o.state = "active"
                o.episodes[-1].update(end=-1, how="")
            follow(o, mk)

        for o in objs:
            if o.state == "parked":
                o.show.setdefault(t, o.static_block)
                continue
            if o.id not in done:
                o.unseen += 1
                o.show[t] = -1
            ep = o.episodes[-1]
            if o.state == "tentative":
                fr = o.vacancy(D, K, c2w[t], valid, tol)
                o.vacated |= fr[1] >= 30 and fr[0] < 0.5
                if o.vacated and np.linalg.norm(o.centre - np.median(o.X, 0)) >= args.confirm:
                    o.state = "active"; ep["confirmed"] = t
                elif t - ep["start"] > 30 or o.unseen >= 5:            # not a pick-up: its points go back
                    pm.alive[torch.from_numpy(o.idx).to(pm.dev)] = True
                    for f in range(ep["start"], t + 1):
                        o.show[f] = o.static_block
                    o.episodes.pop()
                    o.state, o.cool, o.centre = "parked", t + 30, np.median(o.X, 0)
                    dynid[dynid == o.id] = 0
            elif o.state == "active" and (o.still >= args.still and not o.unseen or o.unseen >= 3 and o.still >= 2):
                # put down: still for --still frames, or still when last seen; its last points go into the map
                idx = insert(pm, t, *o.last, o.id, cams[t])
                if len(idx) >= 30:
                    o.place(idx, pm.xyz_g[idx[0]:pm.N].cpu().numpy().astype(np.float64), pm.rgb[-1], np.full(len(idx), t), cams)
                    o.show[t] = o.static_block
                    o.state = "parked"; ep["end"], ep["how"] = t, "put down"
            elif o.state == "active" and o.unseen >= args.lost:
                o.state = "lost"; ep["end"], ep["how"] = t, "lost"

        # pick-ups: moving components not followed
        for r in regs:
            if r["kind"] != "moving" or r["used"] or (r["mask"] & foot).sum() > 0.3 * r["area"]:
                continue
            P = Xf[r["mask"]]
            P = P[np.random.default_rng(t).choice(len(P), min(len(P), 3000), replace=False)]
            o, how = None, "start"
            parked = [q for q in objs if q.state == "parked" and q.cool < t]
            if parked:
                ct = cKDTree(P)
                hit = [int(np.isfinite(ct.query(q.X, distance_upper_bound=0.1, workers=-1)[0]).sum()) for q in parked]
                if max(hit) >= 100:
                    o = parked[int(np.argmax(hit))]
            if o is None and (L := nearest_label(pm, P)) and not any(q.id == L for q in objs) \
                    and (got := instance_points(pm, L, P.mean(0), args.max_obj)):
                o = Obj(L, t)
                o.place(got[0], got[1], np.concatenate(pm.rgb)[got[0]], np.concatenate(pm.frm)[got[0]], cams)
                o.proto = protos[L] / np.linalg.norm(protos[L]) if L in protos else r["feat"]
                objs.append(o)
            if o is None and r["area"] >= 3000 and r["un"] >= 0.5:  # out of view pick-up: an instance by appearance
                labs = [L for L in protos if not any(q.id == L for q in objs)]
                if labs:
                    Pm = np.stack([protos[L] / np.linalg.norm(protos[L]) for L in labs])
                    s = Pm @ r["feat"]
                    L = labs[int(s.argmax())]
                    reid_run[L] = reid_run.get(L, (t - 1, 0))
                    reid_run[L] = (t, reid_run[L][1] + 1 if reid_run[L][0] == t - 1 else 1) if s.max() >= args.reid else (t, 0)
                    if reid_run[L][1] >= 3 and (got := instance_points(pm, L, None, args.max_obj)):
                        o, how = Obj(L, t), "re-id"
                        o.place(got[0], got[1], np.concatenate(pm.rgb)[got[0]], np.concatenate(pm.frm)[got[0]], cams)
                        o.proto = Pm[int(s.argmax())]
                        objs.append(o)
            if o is None:
                continue
            pm.alive[torch.from_numpy(o.idx).to(pm.dev)] = False
            o.episodes.append({"start": t, "confirmed": t if how == "re-id" else -1, "end": -1, "how": "", "by": how})
            o.state, o.unseen, o.still, o.vacated = ("active" if how == "re-id" else "tentative"), 0, 0, False
            r["used"] = True
            follow(o, r["mask"], learn=False)                     # the moving part may be the hand: not learnt

        # nor the unexplained points within 10 cm of a followed object (parts its region missed) or, while tentative, of
        # where it was picked up (it may still be there)
        cand = np.flatnonzero(un.ravel())
        for o in objs:
            near = ([o.blocks[o.show[t]]] if o.state != "parked" and o.show.get(t, -1) >= 0 else []) + ([o.X] if o.state == "tentative" else [])
            for Q in near:
                if len(cand):
                    d = cKDTree(Q).query(Xf.reshape(-1, 3)[cand], distance_upper_bound=0.1, workers=-1)[0]
                    foot.ravel()[cand[np.isfinite(d)]] = True
        excl = cv2.dilate((moving | foot).astype(np.uint8), k3, iterations=4).astype(bool)
        pm.add(t, D, K, c2w[t], img, ((cls == pm.EMPTY) | (cls == pm.FRONT)) & ~excl, ids)
        Image.fromarray(dynid).save(out / f"dynamic_ids/{t:06d}.png")
        if t % 50 == 0:
            print(f"frame {t}: {pm.N - pm.n_removed} map points, moving px {moving.sum()}, objects "
                  + ", ".join(f"{o.id}:{o.state}" for o in objs), flush=True)

    # static map without the objects' points; viewer blocks of the objects that were moved
    for o in objs:
        for idx in o.all_idx:
            pm.alive[torch.from_numpy(idx).to(pm.dev)] = False
    xyz, frm, live, _ = pm.write(out, V, smeta, args.name, n)
    write_inst3d(out, V, args.ids, pm.labels.lab[:pm.N][live], xyz, frm, n, src / "sam31" / args.ids / "merged")
    d = V / "dynamic" / args.tag
    d.mkdir(parents=True, exist_ok=True)
    res = []
    for o in objs:
        if not any(e["confirmed"] >= 0 for e in o.episodes):
            continue
        first = int(min(np.concatenate(pm.frm)[o.all_idx[0]].min(), o.first))
        np.concatenate(o.blocks).tofile(d / f"obj_{o.id}.xyz")
        np.concatenate(o.colors).tofile(d / f"obj_{o.id}.rgb")
        cnt = [len(b) for b in o.blocks]
        res.append({"id": o.id, "color": "#%02x%02x%02x" % tuple(color(o.id)), "first": first,
                    "blocks": [[int(a), int(c)] for a, c in zip(np.cumsum([0] + cnt[:-1]), cnt)],
                    "centres": [np.round(np.median(b, 0), 3).tolist() for b in o.blocks],
                    "show": [o.show.get(f, 0 if f < o.first else -1) for f in range(first, n)], "episodes": o.episodes})
        print(f"object {o.id}: " + "; ".join(f"{e['start']}-{e['end']} ({e['by']}, {e['how'] or 'open'}, confirmed {e['confirmed']})"
                                             for e in o.episodes), flush=True)
    json.dump({"objects": res}, open(V / "dynamic" / f"{args.tag}.json", "w"))
    json.dump([args.tag], open(V / "dynamic/index.json", "w"))
    json.dump([{"id": o.id, "episodes": o.episodes} for o in objs], open(out / "objects.json", "w"))
    print(f"{len(res)} moved objects -> {V / 'dynamic' / args.tag}.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_map", help="source run (depth, ids, feat)")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--out", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_move")
    ap.add_argument("--ids", default="sam_map10cm_obj")
    ap.add_argument("--feat", default="dinov3_vitl16")
    ap.add_argument("--tag", default="move")
    ap.add_argument("--tol_rel", type=float, default=0.03)
    ap.add_argument("--tol_abs", type=float, default=0.03)
    ap.add_argument("--min_area", type=int, default=400)
    ap.add_argument("--max_obj", type=int, default=30000)
    ap.add_argument("--link", type=float, default=0.5, help="DINOv3 cosine to follow an object")
    ap.add_argument("--sure", type=float, default=0.85, help="DINOv3 cosine to follow onto a SAM mask the map explains (an object put against a wall)")
    ap.add_argument("--reid", type=float, default=0.75, help="DINOv3 cosine to find a lost object / an out-of-view pick-up")
    ap.add_argument("--confirm", type=float, default=0.2)
    ap.add_argument("--still", type=int, default=3)
    ap.add_argument("--lost", type=int, default=30)
    ap.add_argument("--inst_match", type=int, default=0, help="map_fuse.py --inst_match (min points; 0 = off)")
    main(ap.parse_args())
