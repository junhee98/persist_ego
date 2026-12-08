"""Static instances by clustering the masks of the whole sequence on the MPS points they share (MaskClustering-like).

Nodes: the SAM masks of every frame (sam_points/<src> label maps). Evidence: an MPS point (uid) seen in frames t and t'
(within --window frames) inside mask A at t and mask B at t'. Edge A-B: both ways, of A's points seen at t' the share
inside B, and of B's points seen at t the share inside A (points in no mask at that frame left out); weight = the
smaller, kept with >= --min_pts shared points. Clusters: average linkage on this graph - the two clusters whose mask
pairs have the highest mean weight merge first, until the best mean is < --join (a single wrong edge cannot chain).
Then (points live a few seconds) clusters on one 3D place that look alike merge (stage 2, see below).
Clusters seen in >= --min_frames frames get ids. Writes sam31/<tag>/merged (assoc_dyn.save layout)."""

import argparse
import collections
import heapq
import json
from pathlib import Path

import numpy as np
import pandas as pd

from assoc_dyn import save

PERSIST_EGO = Path(__file__).resolve().parents[1]


def average_linkage(n, A, B, W, join):
    """Clusters of n nodes: the two clusters with the highest mean weight over their linked pairs merge first, while
    that mean is >= join. Returns each node's cluster (a node index)."""
    parent = list(range(n)); link = collections.defaultdict(dict)   # cluster -> {cluster: [sum w, pairs]}
    for a, b, w in zip(A.tolist(), B.tolist(), W.tolist()):
        if a == b:
            continue
        s = link[a].setdefault(b, [0.0, 0]); s[0] += w; s[1] += 1
        link[b][a] = s
    heap = [(-s[0] / s[1], a, b) for a in link for b, s in link[a].items() if a < b]
    heapq.heapify(heap); alive = set(range(n))
    while heap:
        neg, a, b = heapq.heappop(heap)
        if -neg < join:
            break
        if a not in alive or b not in alive or b not in link[a] or abs(link[a][b][0] / link[a][b][1] + neg) > 1e-12:
            continue
        for c, s in link.pop(b).items():                   # b joins a: combine its links
            if c == a:
                continue
            t_ = link[a].setdefault(c, [0.0, 0]); t_[0] += s[0]; t_[1] += s[1]
            link[c].pop(b, None); link[c][a] = t_
            heapq.heappush(heap, (-t_[0] / t_[1], min(a, c), max(a, c)))
        link[a].pop(b, None); alive.discard(b); parent[b] = a
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    return np.array([find(i) for i in range(n)])


def main(args):
    run = Path(args.output) / args.name; src = run / "sam_points" / args.src
    n = len(list((run / "da3/mps_points").glob("frame_*.npz")))
    rows, labs, nodes = [], [], {}                         # nodes: (t, k) -> index
    for t in range(n):
        lab = np.load(src / f"frame_{t:06d}.npz")["label"]; labs.append(lab)
        pz = np.load(run / f"da3/mps_points/frame_{t}.npz")
        k = lab[pz["v"].astype(int), pz["u"].astype(int)]
        for kk in np.unique(lab[lab > 0]):
            nodes[(t, int(kk))] = len(nodes)
        rows.append(pd.DataFrame({"uid": pz["uid"], "t": t, "k": k.astype(np.int32)}))
    df = pd.concat(rows, ignore_index=True)
    df = df[df.groupby("uid").t.transform("size") > 1]       # points seen in one frame only carry no link
    print(f"{n} frames, {len(nodes)} masks, {len(df)} point sightings in >1 frame", flush=True)
    # A's points seen at t': where they are (mask or none) -> counts per (A, t', B) and per (A, t') over masks
    pr = df.merge(df, on="uid", suffixes=("a", "b"))
    pr = pr[(pr.ta != pr.tb) & ((pr.ta - pr.tb).abs() <= args.window) & (pr.ka > 0) & (pr.kb > 0)]
    cnt = pr.groupby(["ta", "ka", "tb", "kb"]).size().rename("c").reset_index()
    tot = cnt.groupby(["ta", "ka", "tb"]).c.transform("sum")
    cnt["share"] = cnt.c / tot
    fw = cnt.set_index(["ta", "ka", "tb", "kb"])
    back = fw.share.rename("back"); back.index = back.index.set_names(["tb", "kb", "ta", "ka"])
    e = fw.join(back.reorder_levels(["ta", "ka", "tb", "kb"]), how="inner").reset_index()
    e = e[(e.ta < e.tb) & (e.c >= args.min_pts)]
    e["w"] = np.minimum(e.share, e.back)
    A = np.array([nodes[(a, b)] for a, b in zip(e.ta, e.ka)]); B = np.array([nodes[(a, b)] for a, b in zip(e.tb, e.kb)])
    print(f"{len(e)} edges, weight q25/q50/q75 {np.round(np.percentile(e.w, [25, 50, 75]), 2)}", flush=True)
    root = average_linkage(len(nodes), A, B, e.w.to_numpy(), args.join)     # 1 short range: shared points
    print(f"stage 1: {len(np.unique(root))} clusters", flush=True)
    keys = np.array(list(nodes.keys()), np.int32)          # short-range clusters (tracklets) for the linker
    (run / "maskgraph").mkdir(exist_ok=True)
    np.savez_compressed(run / f"maskgraph/{args.tag}_tracklets.npz", t=keys[:, 0], k=keys[:, 1], tracklet=root[np.arange(len(nodes))])
    if args.stage == 1:
        return
    # 2 long range (a static object stays where it was): a cluster's 3D place = the --voxel cells of its masks' points;
    #   two clusters on one place (the smaller's cells >= --place inside the other's) that look alike (mean SAM feature
    #   cos >= --look) are one object; average linkage again, places and looks pooled as clusters merge
    nid = {v: k for k, v in nodes.items()}
    cells, feat = collections.defaultdict(set), collections.defaultdict(list)
    for t in range(n):
        pz = np.load(run / f"da3/mps_points/frame_{t}.npz"); z = np.load(src / f"frame_{t:06d}.npz")
        k = labs[t][pz["v"].astype(int), pz["u"].astype(int)]
        vox = np.floor(pz["xyz"] / args.voxel).astype(np.int64)
        for kk in np.unique(k[k > 0]).tolist():
            r = root[nodes[(t, kk)]]
            cells[r].update(map(tuple, vox[k == kk].tolist()))
        if "s2" in z.files:
            for kk in np.unique(labs[t][labs[t] > 0]).tolist():
                f = z["s2"][kk - 1].astype(np.float32); feat[root[nodes[(t, kk)]]].append(f / (np.linalg.norm(f) + 1e-6))
    R = sorted(r for r in cells if len(cells[r]) >= args.min_cells)
    mf = {r: np.mean(feat[r], 0) for r in R if feat[r]}
    inv = collections.defaultdict(list)
    for r in R:
        for c in cells[r]:
            inv[c].append(r)
    share = collections.Counter()
    for c, rs in inv.items():
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                share[(rs[i], rs[j])] += 1
    A2, B2, W2 = [], [], []
    for (a, b), m in share.items():
        ov = m / min(len(cells[a]), len(cells[b]))
        if ov >= args.place and a in mf and b in mf:
            cs = float(mf[a] @ mf[b] / (np.linalg.norm(mf[a]) * np.linalg.norm(mf[b]) + 1e-9))
            if cs >= args.look:
                A2.append(a); B2.append(b); W2.append(ov)
    root2 = average_linkage(len(nodes), np.array(A2, int), np.array(B2, int), np.array(W2), args.place)
    root = root2[root]
    print(f"stage 2: {len(A2)} place links, {len(np.unique(root))} clusters", flush=True)
    frames_of = collections.defaultdict(set)
    for (t, k), i in nodes.items():
        frames_of[root[i]].add(t)
    ids = {}
    for r in sorted(frames_of, key=lambda r: min(frames_of[r])):
        if len(frames_of[r]) >= args.min_frames:
            ids[r] = len(ids) + 1
    frames = [(labs[t], {k: ids.get(root[nodes[(t, k)]], 0) for k in np.unique(labs[t][labs[t] > 0]).tolist()}) for t in range(n)]
    for tg in (args.tag, f"{args.tag}_final"):             # offline: the online and the final record are one
        save(run, tg, frames, [[] for _ in frames], {"n_instances": len(ids), "params": vars(args), "moved_ids": []})
    print(f"{len(np.unique(root))} clusters, {len(ids)} ids (seen in >= {args.min_frames} frames)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="sam_mps")
    ap.add_argument("--tag", default="mg")
    ap.add_argument("--window", type=int, default=30, help="frames apart a shared point may link two masks")
    ap.add_argument("--min_pts", type=int, default=3)
    ap.add_argument("--join", type=float, default=0.5, help="clusters merge while their mean edge weight is >= this")
    ap.add_argument("--min_frames", type=int, default=3)
    ap.add_argument("--stage", type=int, default=2, help="1: only the short-range clusters (maskgraph/<tag>_tracklets.npz)")
    ap.add_argument("--voxel", type=float, default=0.04)
    ap.add_argument("--place", type=float, default=0.5, help="stage 2: share of the smaller cluster's cells inside the other's")
    ap.add_argument("--look", type=float, default=0.65, help="stage 2: mean SAM feature cos")
    ap.add_argument("--min_cells", type=int, default=5)
    main(ap.parse_args())
