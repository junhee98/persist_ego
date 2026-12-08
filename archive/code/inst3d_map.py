"""3D instance map: accumulate linked per-frame ids (sam31/<tag>/merged/ids) into 3 cm voxels and clean them per instance.

Per frame t: every --stride-th pixel with an id and depth (the run's depth + pose, the viewer cloud's confidence
filter) votes for its id in its voxel; ids that were dynamic at t (merged/states.json, assoc_dyn.py) do not vote (a
moving object has no fixed place; it votes again once put down). Then:
  merge      (--merge > 0) ids fragmented over the same object are joined: two ids that both got >= --min_obs votes in
             >= --merge of the smaller one's such voxels are merged (best overlap first), unless the two groups were ever
             seen as separate masks in one frame (both >= --co_px sampled pixels), e.g. a shelf and its book
  owner      each voxel's most voted id, kept if it got >= --min_obs votes and >= --min_purity of the voxel's votes
  mask fill  (--fill_share > 0) a raw SAM mask (sam_points/<src>) left unlinked (id 0: e.g. one of several masks on a wall,
             static linking being one-to-one) whose owned voxels are >= --fill_share one id's (and cover >= --fill_cover
             of it) votes for that id with its unlinked pixels; owners are recomputed
  pieces     an instance's voxels split into connected pieces (neighbours within --link voxels); pieces smaller than
             --min_piece of its largest piece are dropped (depth outliers, mask bleed onto far surfaces)
  smoothing  (--smooth > 0) observed voxels without an owner (one vote, contested, or only id-less pixels) take the
             id of >= --smooth_min of their owned 26-neighbours if it is >= 0.6 of them; repeated --smooth times
Writes sam31/<tag>/map3d.npz (voxel centres, ids, votes), map3d.json (per id: voxels, box, frames that voted) and, for
the viewer, inst3d/<out> labelling the viewer cloud's points by the voxel they fall in (0 = no instance).
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from export_sam31_viewer import color
from export_viewer import cloud_mask, load_valid_mask, unproject

PERSIST_EGO = Path(__file__).resolve().parents[1]
S = 504
OFF = 1 << 20


def vkey(ijk):
    ijk = ijk + OFF
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def unkey(k):
    return np.stack([(k >> 42) & 0x1FFFFF, (k >> 21) & 0x1FFFFF, k & 0x1FFFFF], 1) - OFF


def merge_ids(keys, ids, seen_apart, args):
    """alias {id: root} joining ids that share well-observed voxels and were never separate masks in one frame."""
    pair, cnt = np.unique(np.stack([keys, ids], 1), axis=0, return_counts=True)
    sup = pd.DataFrame(pair[cnt >= args.min_obs], columns=["k", "i"])
    size = sup.groupby("i").size()
    j = sup.merge(sup, on="k")
    j = j[j.i_x < j.i_y].groupby(["i_x", "i_y"]).size().reset_index(name="shared")
    j["ov"] = j.shared / np.minimum(size[j.i_x].to_numpy(), size[j.i_y].to_numpy())
    j = j[j.ov >= args.merge].sort_values("ov", ascending=False)
    root, members = {}, {}
    find = lambda a: root.get(a, a)
    for a, b, ov in zip(j.i_x, j.i_y, j.ov):
        ra, rb = find(int(a)), find(int(b))
        if ra == rb:
            continue
        A, B = members.get(ra, {ra}), members.get(rb, {rb})
        if any((min(x, y), max(x, y)) in seen_apart for x in A for y in B):
            continue
        r, o = min(ra, rb), max(ra, rb)                        # the earlier id survives
        members[r] = A | B; members.pop(o, None)
        for x in members[r]:
            root[x] = r
        print(f"merge {sorted(members[r])} (overlap {ov:.2f})", flush=True)
    return {a: r for a, r in root.items() if a != r}


def owners(keys, ids, args):
    """per voxel: (keys, owner id, its votes) for voxels whose best id has >= --min_obs votes and >= --min_purity."""
    pair, cnt = np.unique(np.stack([keys, ids], 1), axis=0, return_counts=True)
    uk, inv = np.unique(pair[:, 0], return_inverse=True)
    total = np.bincount(inv, weights=cnt)
    o = np.lexsort((-cnt, inv))                               # per voxel, most votes first
    first = o[np.r_[0, np.flatnonzero(np.diff(inv[o])) + 1]]
    best_id, best_cnt = pair[first, 1], cnt[first]
    ok = (best_cnt >= args.min_obs) & (best_cnt >= args.min_purity * total)
    print(f"{len(uk)} voxels voted, {ok.sum()} owned by {len(np.unique(best_id[ok]))} ids", flush=True)
    return uk[ok], best_id[ok], best_cnt[ok]


def lookup(vk, vid, k):
    """owner of voxel keys k (0: none); vk sorted."""
    j = np.searchsorted(vk, k).clip(0, len(vk) - 1)
    return np.where(vk[j] == k, vid[j], 0)


def main(args):
    run = Path(args.output) / args.name
    tag = run / "sam31" / args.tag / "merged"
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
    n = len(c2w)
    valid = load_valid_mask(run / "valid_mask.png", S, S)
    cf = json.load(open(run / "viewer/meta.json"))["cloud_filter"]
    states = json.load(open(tag / "states.json")) if (tag / "states.json").exists() else [[]] * n
    gv, gu = np.mgrid[args.stride // 2:S:args.stride, args.stride // 2:S:args.stride]
    keys, ids, frames_of, seen_apart = [], [], collections.defaultdict(set), set()
    tvote = []                                                # frame of each vote (--latest)
    fr = []                                                   # per frame: all kept pixels' voxel, id (-1 dynamic), raw mask
    for t in range(n):
        z = np.load(run / f"da3/results_output/frame_{t}.npz")
        keep = cloud_mask(z["depth"], z["conf"], valid, cf["conf_coef"], cf["max_depth"])[gv, gu]
        im = np.array(Image.open(tag / f"ids/{t:06d}.png").resize((S, S), Image.NEAREST)).astype(np.int64)[gv, gu]
        if states[t]:
            im[np.isin(im, states[t])] = -1
        m = keep & (im > 0)
        kall = vkey(np.floor(unproject(z["depth"], z["intrinsics"], c2w[t])[gv, gu][keep] / args.voxel).astype(np.int64))
        keys.append(kall[m[keep]]); ids.append(im[m]); tvote.append(np.full(int(m.sum()), t))
        if args.fill_share > 0 or args.smooth > 0:
            raw = np.load(run / f"sam_points/{args.src}/frame_{t:06d}.npz")["label"][gv, gu][keep] if args.fill_share > 0 else None
            fr.append((kall, im[keep], raw))
        u, c = np.unique(im[m], return_counts=True)
        for i in u:
            frames_of[int(i)].add(t)
        co = sorted(int(i) for i in u[c >= args.co_px])
        seen_apart.update((a, b) for k, a in enumerate(co) for b in co[k + 1:])
    keys, ids, tvote = np.concatenate(keys), np.concatenate(ids), np.concatenate(tvote)
    alias = merge_ids(keys, ids, seen_apart, args) if args.merge > 0 else {}
    if alias:
        lut = np.arange(ids.max() + 1); lut[list(alias)] = list(alias.values()); ids = lut[ids]
        for a, r in alias.items():
            frames_of[r] |= frames_of.pop(a, set())
    vk, vid, vcnt = owners(keys, ids, args)
    if args.fill_share > 0:                                   # unlinked raw masks lying on one id's voxels vote for it
        fk, fi, nm = [], [], 0
        ft = []
        for t_, (kall, im, raw) in enumerate(fr):
            if alias:
                im = np.where(im > 0, lut[im.clip(0)], im)
            own = lookup(vk, vid, kall)
            for k in np.unique(raw[(im == 0) & (raw > 0)]):
                sel = raw == k
                un = sel & (im == 0)
                if un.sum() < 20:
                    continue
                o = own[sel]; o = o[o > 0]
                if len(o) < args.fill_cover * sel.sum():
                    continue
                i, c = collections.Counter(o.tolist()).most_common(1)[0]
                if c >= args.fill_share * len(o):
                    fk.append(kall[un]); fi.append(np.full(un.sum(), i)); ft.append(np.full(un.sum(), t_)); nm += 1
        print(f"mask fill: {nm} unlinked masks, {sum(map(len, fk))} pixel votes", flush=True)
        if fk:
            keys, ids, tvote = np.concatenate([keys] + fk), np.concatenate([ids] + fi), np.concatenate([tvote] + ft)
            vk, vid, vcnt = owners(keys, ids, args)
    # per instance: keep the large connected pieces
    centres = (unkey(vk) + 0.5) * args.voxel
    keep = np.zeros(len(vk), bool)
    if args.latest:                                           # last frame each owned voxel got a vote from its owner
        lt = pd.DataFrame({"k": keys, "i": ids, "t": tvote}).groupby(["k", "i"])["t"].max()
        vlast = lt.reindex(pd.MultiIndex.from_arrays([vk, vid])).to_numpy()
    for i in np.unique(vid):
        sel = np.flatnonzero(vid == i)
        if len(sel) == 1:
            keep[sel] = True; continue
        pr = cKDTree(centres[sel]).query_pairs(args.link * args.voxel * 1.01, output_type="ndarray")
        g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(sel), len(sel)))
        nc, lab = connected_components(g, directed=False)
        size = np.bincount(lab)
        kp = sel[size[lab] >= args.min_piece * size.max()]
        if args.latest and len(kp) > 1:                       # places > --latest m apart: keep the last seen one
            cell = np.floor(centres[kp] / args.latest).astype(np.int64)
            uc, ci = np.unique(cell, axis=0, return_inverse=True)
            ci = ci.ravel()
            pr = cKDTree(uc).query_pairs(3 ** 0.5 + 1e-3, output_type="ndarray")
            g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(uc), len(uc)))
            nc, cl = connected_components(g, directed=False)
            if nc > 1:
                place = cl[ci]
                last_of = np.zeros(nc); np.maximum.at(last_of, place, vlast[kp])
                kp = kp[place == last_of.argmax()]
        keep[kp] = True
    vk, vid, vcnt, centres = vk[keep], vid[keep], vcnt[keep], centres[keep]
    print(f"after dropping small pieces: {len(vk)} voxels, {len(np.unique(vid))} ids", flush=True)
    if args.smooth > 0:                                       # observed, unowned voxels take their neighbours' id
        cand = np.setdiff1d(np.unique(np.concatenate([f[0][f[1] >= 0] for f in fr])), vk)
        for it in range(args.smooth):
            cc = (unkey(cand) + 0.5) * args.voxel
            nb = cKDTree(centres).query_ball_point(cc, args.voxel * 3 ** 0.5 * 1.01)
            ni, nk = [], []
            for j, lst in enumerate(nb):
                if len(lst) >= args.smooth_min:
                    i, c = collections.Counter(vid[lst].tolist()).most_common(1)[0]
                    if c >= args.smooth_min and c >= 0.6 * len(lst):
                        ni.append(i); nk.append(j)
            if not nk:
                break
            nk = np.array(nk)
            vk, vid, vcnt = np.r_[vk, cand[nk]], np.r_[vid, ni], np.r_[vcnt, np.zeros(len(nk), vcnt.dtype)]
            centres = np.r_[centres, cc[nk]]; cand = np.delete(cand, nk)
            o = np.argsort(vk); vk, vid, vcnt, centres = vk[o], vid[o], vcnt[o], centres[o]
            print(f"smoothing {it + 1}: +{len(nk)} voxels", flush=True)
    out = run / "sam31" / args.tag
    np.savez_compressed(out / f"{args.map}.npz", centres=centres.astype(np.float32), ids=vid, votes=vcnt, voxel=args.voxel,
                        alias=np.array(sorted(alias.items()), np.int64).reshape(-1, 2))
    info = {}
    for i in np.unique(vid):
        P = centres[vid == i]
        info[int(i)] = {"voxels": int(len(P)), "box_min": P.min(0).round(3).tolist(), "box_max": P.max(0).round(3).tolist(),
                        "n_frames": len(frames_of[int(i)])}
    json.dump({"params": vars(args), "instances": info}, open(out / f"{args.map}.json", "w"))
    # viewer: label the viewer cloud's points by their voxel's owner
    tree = cKDTree(centres)
    V = run / "viewer"; meta = json.load(open(V / "meta.json"))
    vout = V / "inst3d" / args.out
    vout.mkdir(parents=True, exist_ok=True)
    n_pts, xyz_sum, labelled, tot = collections.Counter(), {}, 0, 0
    for ch in meta["chunks"]:
        X = np.fromfile(V / f"pcd/chunk_{ch['id']:02d}.xyz", np.float32).reshape(-1, 3)
        k = vkey(np.floor(X.astype(np.float64) / args.voxel).astype(np.int64))
        lab = lookup(vk, vid, k)
        if args.smooth > 0:                                   # points off every owned voxel: nearest within one voxel
            z0 = np.flatnonzero(lab == 0)
            d, j = tree.query(X[z0], distance_upper_bound=args.voxel)
            lab[z0[np.isfinite(d)]] = vid[j[np.isfinite(d)]]
        lab.astype(np.uint16).tofile(vout / f"chunk_{ch['id']:02d}.ids")
        for j in np.unique(lab[lab > 0]):
            m = lab == j; n_pts[int(j)] += int(m.sum()); xyz_sum[int(j)] = xyz_sum.get(int(j), 0) + X[m].sum(0)
        labelled += int((lab > 0).sum()); tot += len(lab)
    hexc = lambda j: "#%02x%02x%02x" % tuple(color(j))
    json.dump({j: {"color": hexc(j), "n_points": c, "n_frames": len(frames_of[j]),
                   "first": min(frames_of[j], default=-1), "last": max(frames_of[j], default=-1),
                   "center": [round(float(x), 3) for x in xyz_sum[j] / c]} for j, c in n_pts.items()},
              open(vout / "instances.json", "w"))
    json.dump({"labelled_frac": labelled / max(tot, 1), "n_points": tot, "n_instances": len(n_pts)}, open(vout / "meta.json", "w"))
    idx = V / "inst3d/index.json"
    json.dump(sorted(set(json.load(open(idx)) if idx.exists() else []) | {args.out}), open(idx, "w"))
    print(f"viewer inst3d [{args.out}]: {labelled / max(tot, 1):.0%} of {tot} points labelled", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_hold")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--tag", default="dk3_final")
    ap.add_argument("--out", default=None, help="viewer inst3d tag (default <tag>_map)")
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min_obs", type=int, default=2)
    ap.add_argument("--min_purity", type=float, default=0.5)
    ap.add_argument("--link", type=float, default=1.8, help="voxels within this many voxel sizes are connected")
    ap.add_argument("--merge", type=float, default=0.0, help="join ids sharing this share of the smaller one's voxels (0 = off)")
    ap.add_argument("--co_px", type=int, default=10, help="ids with this many sampled pixels in one frame were seen apart")
    ap.add_argument("--map", default="map3d", help="output name under sam31/<tag>")
    ap.add_argument("--src", default="sam_on5_dyn", help="--fill_share: raw SAM masks sam_points/<src>")
    ap.add_argument("--fill_share", type=float, default=0.0, help="mask fill: dominant id's share of the mask's owned voxels (0 = off)")
    ap.add_argument("--fill_cover", type=float, default=0.3, help="mask fill: owned share of the mask's pixels")
    ap.add_argument("--smooth", type=int, default=0, help="neighbour-majority passes over unowned observed voxels (0 = off)")
    ap.add_argument("--smooth_min", type=int, default=3)
    ap.add_argument("--latest", type=float, default=0.0, help="an id's places more than this apart (m): keep only the last seen one (0 = off; moved objects)")
    ap.add_argument("--min_piece", type=float, default=0.2, help="drop pieces smaller than this share of the largest")
    a = ap.parse_args()
    a.out = a.out or f"{a.tag}_map"
    main(a)
