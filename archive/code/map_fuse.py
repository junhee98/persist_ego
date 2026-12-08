"""Online global point map: on a revisit, a frame adds points only where the map has no surface yet.

Per frame t (DA3 depth + GT pose of --name), on the viewer cloud's pixels (valid, depth > 0, conf > frame mean x coef):
  1 render   the map into the camera: z-buffer of the map points, each splatted as a square of its voxel's size
  2 compare  frame depth d vs map depth Dm per pixel, tol = --tol_rel x d + --tol_abs (the 3D prompts' depth test):
               no map surface      -> new   (unseen area)
               |d - Dm| <= tol     -> known (nothing added)
               d < Dm - tol        -> new   (surface in front of the map, e.g. an object that moved in)
               d > Dm + tol        -> behind (the map surface is in front of what the frame sees: nothing added)
             map points seen at their own pixel: within tol -> obs + 1, frame depth behind them (seen through) -> miss + 1;
             a point seen through >= --carve times and more often than seen again is removed (wrong depth of an earlier
             frame, or a moved object) before the comparison, so the surface behind it gets added
  3 add      the new pixels' points, one per --voxel cell (first pixel)
  --inst_match n  with --ids, first (right after the render) every id of the frame seen again is matched in 3D with its
             map points instead of being added as another layer, per instance:
               match   the mask's points (every 2nd pixel) vs the alive map points voted to the same id in view (>= n each):
                       trimmed point-to-plane ICP (frame normals, no depth edges) with a scale s about the camera
                       (nearest map point within 0.3, 0.15, 0.08, 0.05 x depth)
                       -> matched = mask points within tol of a map point; skipped if < --match_min of the mask (moved
                       object or wrong id)
               fuse    frame and matched map points meet at the weighted mean (weight 1 / depth^2 of an observation; a map
                       point's weight is the sum over the observations it was added or fused with): the mask's depth is
                       scaled by s^a, the matched map points by s^-(1 - a) about the camera, a = w_map / (w_map + w_frame)
               remove  the id's unmatched map points at its mask pixels that lie in front of the fused surface or less than
                       --layer_band x depth behind it, if less reliable than this frame (weight)
             Aligning the frame to the map alone carried the early frames' depth errors into later frames (F5 0.598 -> 0.532)
  labels     with --ids <sam31 tag>: the frame's id map (merged/ids, 0 = no id) labels the points:
               vote   a map point seen again votes for the id at its pixel (streaming majority, id 0 does not vote);
                      a new point starts with the id at its pixel
               first  a point keeps the id of the frame that added it (no revisit update; reference)
  prompts    with --prompt_tag: incremental farthest-point sampling (prompt_online.py) over the frame's new points only,
             so surfaces the map already holds get no new prompts

Writes output/<out>/ (created with links to --name's frames, da3, valid_mask.png, viewer images/depth): viewer/meta.json
+ viewer/pcd/ in export_viewer.py's layout with the points left at the end (grouped by the 64-frame chunk of the frame
that added them, ordered by that frame; the viewer's "grow" shows what each frame adds), map.npz (per point: frame,
obs, miss), stats.json;
with --ids viewer/inst3d/<ids> and <ids>_first, sam31/<ids>{,_first}/merged -> --name's (for eval_lift3d.py);
with --prompt_tag viewer/prompts/<tag>.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

from export_sam31_viewer import color
from export_viewer import cloud_mask, load_valid_mask, unproject, voxel_select

PERSIST_EGO = Path(__file__).resolve().parents[1]
CHUNK, R_MAX = 64, 6


def link(dst: Path, src: Path):
    if not dst.exists() and not dst.is_symlink():
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src.resolve(), dst)


def render(xyz, w2c, K, H, W, voxel):
    """Index of the front map point per pixel (-1 = none) and its depth (inf), points splatted as voxel-sized squares."""
    pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    Z = pc[:, 2]
    ok = Z > 0.05
    u = pc[:, 0] / Z.clamp(min=1e-6) * K[0, 0] + K[0, 2]
    v = pc[:, 1] / Z.clamp(min=1e-6) * K[1, 1] + K[1, 2]
    r = ((voxel * K[0, 0] / Z.clamp(min=1e-6) - 1) / 2).round().clamp(0, R_MAX).long()   # square side ~ voxel
    ok &= (u > -R_MAX) & (v > -R_MAX) & (u < W + R_MAX) & (v < H + R_MAX)
    idx = torch.nonzero(ok)[:, 0]
    ui, vi, r = u[idx].long(), v[idx].long(), r[idx]
    key = ((Z[idx] * 1e4).long() << 32) | idx                 # depth in 0.1 mm, then point index: min = front point
    zbuf = torch.full((H * W,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=xyz.device)
    for rr in range(R_MAX + 1):
        s = r == rr
        if not s.any():
            continue
        us, vs, ks = ui[s], vi[s], key[s]
        for dy in range(-rr, rr + 1):
            for dx in range(-rr, rr + 1):
                uu, vv = us + dx, vs + dy
                m = (uu >= 0) & (vv >= 0) & (uu < W) & (vv < H)
                zbuf.scatter_reduce_(0, (vv[m] * W + uu[m]), ks[m], "amin")
    hit = zbuf != torch.iinfo(torch.int64).max
    front = torch.where(hit, zbuf & 0xFFFFFFFF, -1)
    Dm = torch.where(hit, (zbuf >> 32).double() / 1e4, torch.inf)
    centre = torch.full((len(xyz),), -1, dtype=torch.int64, device=xyz.device)   # own pixel of each point in view
    inb = (u >= 0) & (v >= 0) & (u < W) & (v < H) & (Z > 0.05)
    j = torch.nonzero(inb)[:, 0]
    centre[j] = v[j].long() * W + u[j].long()
    return front.view(H, W), Dm.view(H, W), Z, centre


class Labels:
    """Per map point: voted id (streaming majority, as sam_points_assoc.Votes) and the id of the frame that added it."""
    def __init__(self):
        self.lab, self.conf, self.first = np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int64)

    def add_points(self, ids):
        self.lab = np.concatenate([self.lab, ids]); self.first = np.concatenate([self.first, ids])
        self.conf = np.concatenate([self.conf, (ids > 0).astype(np.int32)])

    def vote(self, pts, ids):
        pts, ids = pts[ids > 0], ids[ids > 0]
        same = self.lab[pts] == ids
        self.conf[pts[same]] += 1
        pts, ids = pts[~same], ids[~same]
        self.conf[pts] -= 1
        flip = self.conf[pts] < 0
        self.lab[pts[flip]] = ids[flip]; self.conf[pts[flip]] = 1


def fps_add(prompts, cand, spacing):
    """Incremental farthest-point sampling: candidates >= spacing from every prompt, farthest first."""
    d = cKDTree(prompts).query(cand)[0] if len(prompts) else np.full(len(cand), np.inf)
    new = []
    while len(cand) and d.max() >= spacing:
        i = int(d.argmax()); new.append(cand[i])
        d = np.minimum(d, np.linalg.norm(cand - cand[i], axis=1))
    return np.array(new).reshape(-1, 3)


class PointMap:
    """The global point map and its per-frame update (steps 1-3 and the labels above); state on the GPU."""
    KNOWN, EMPTY, FRONT, BEHIND = 1, 2, 3, 4

    def __init__(self, voxel, tol_rel, tol_abs, carve, labels, inst_match=0, match_min=0.3, layer_band=0.1,
                 icp_steps=(0.3, 0.15, 0.08, 0.05), dev="cuda", cap=20_000_000):
        self.voxel, self.tol_rel, self.tol_abs, self.carve, self.dev = voxel, tol_rel, tol_abs, carve, dev
        self.inst_match, self.match_min, self.layer_band, self.icp_steps = inst_match, match_min, layer_band, icp_steps
        self.w = torch.zeros(cap, dtype=torch.float32, device=dev)            # --inst_match: per point weight
        self.xyz_g = torch.zeros((cap, 3), dtype=torch.float32, device=dev)
        self.obs, self.miss = torch.zeros(cap, dtype=torch.int32, device=dev), torch.zeros(cap, dtype=torch.int32, device=dev)
        self.alive = torch.zeros(cap, dtype=torch.bool, device=dev)
        self.xyz, self.rgb, self.frm = [], [], []              # per frame: the points it added
        self.N = self.n_removed = 0
        self.labels = Labels() if labels else None
        self.stats = {"pixels": {"new_empty": 0, "new_front": 0, "known": 0, "behind": 0}, "per_frame_added": []}

    def compare(self, D, K, c2w, keep, ids=None):
        """Render, count seen-again / seen-through per map point, vote, carve;
        per-pixel class (0 = not a cloud pixel) and the depth used."""
        H, W = D.shape
        cls = np.zeros((H, W), np.uint8)
        if not self.N:
            cls[keep] = self.EMPTY
            self.stats["pixels"]["new_empty"] += int(keep.sum())
            return cls, D
        dev = self.dev
        Dt, Kt = torch.from_numpy(D).to(dev).double(), torch.from_numpy(K).to(dev).float()
        w2c = torch.from_numpy(np.linalg.inv(c2w)).to(dev).float()
        kp = torch.from_numpy(keep).to(dev)
        a = torch.nonzero(self.alive[:self.N])[:, 0]           # render works on the alive points, a maps back
        front, Dm, Zp, centre = render(self.xyz_g[a], w2c, Kt, H, W, self.voxel)
        if self.inst_match:
            D, moved = self.match(D, K, c2w, keep, ids, a)
            Dt = torch.from_numpy(D).to(dev).double()
            if moved:                                          # the map points moved or were removed: render again
                a = torch.nonzero(self.alive[:self.N])[:, 0]
                front, Dm, Zp, centre = render(self.xyz_g[a], w2c, Kt, H, W, self.voxel)
        # map points at their own pixel: seen again (obs) or seen through (miss); front point of that pixel only
        j = torch.nonzero(centre >= 0)[:, 0]
        c = centre[j]
        win = front.view(-1)[c] == j
        j, c = j[win], c[win]
        dc = Dt.view(-1)[c]
        ok = kp.view(-1)[c]
        tc = self.tol_rel * dc + self.tol_abs
        seen_again, through = ok & ((dc - Zp[j]).abs() <= tc), ok & (dc > Zp[j] + tc)
        g = a[j]
        self.obs[g[seen_again]] += 1
        self.miss[g[through]] += 1
        if self.labels is not None:
            self.labels.vote(g[seen_again].cpu().numpy(), ids.reshape(-1)[c[seen_again].cpu().numpy()])
        if self.carve:
            gone = g[through]
            gone = gone[(self.miss[gone] >= self.carve) & (self.miss[gone] > self.obs[gone])]
            if len(gone):
                self.alive[gone] = False; self.n_removed += len(gone)
                a = torch.nonzero(self.alive[:self.N])[:, 0]
                front, Dm, Zp, centre = render(self.xyz_g[a], w2c, Kt, H, W, self.voxel)
        tol = self.tol_rel * Dt + self.tol_abs
        empty, infront = ~torch.isfinite(Dm), Dt < Dm - tol
        known, behind = ~empty & ~infront & (Dt <= Dm + tol), ~empty & (Dt > Dm + tol)
        for k, v, m in (("new_empty", self.EMPTY, empty), ("new_front", self.FRONT, infront & ~empty), ("known", self.KNOWN, known),
                        ("behind", self.BEHIND, behind)):
            m = (m & kp).cpu().numpy()
            cls[m] = v
            self.stats["pixels"][k] += int(m.sum())
        return cls, D

    def match(self, D, K, c2w, keep, ids, a):
        """--inst_match: per id of the frame, 3D matching of its mask points with the map points voted to the same id,
        fusion of the matched points, removal of the id's unmatched map layers (module docstring)."""
        H, W = D.shape
        w2c = np.linalg.inv(c2w)
        cam = c2w[:3, 3]
        xyz = self.xyz_g[a].cpu().numpy().astype(np.float64)
        pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        Z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = pc[:, 0] / Z * K[0, 0] + K[0, 2], pc[:, 1] / Z * K[1, 1] + K[1, 2]
        inv = np.flatnonzero((Z > 0.05) & (u >= 0) & (v >= 0) & (u < W) & (v < H))      # map points in view
        a_np = a.cpu().numpy()
        lab = self.labels.lab[a_np[inv]]
        P = unproject(D, K, c2w)
        Nf = np.zeros_like(P)                                                       # frame normals from pixel neighbours
        dx, dy = P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1]
        Nf[1:-1, 1:-1] = np.cross(dx, dy)
        Nf /= np.maximum(np.linalg.norm(Nf, axis=2, keepdims=True), 1e-9)
        smooth = np.zeros((H, W), bool)                                             # no depth edge around the pixel
        Dp = np.pad(D, 1, mode="edge")
        smooth[:] = np.max([np.abs(Dp[1 + y:H + 1 + y, 1 + x:W + 1 + x] - D) for y, x in ((-1, 0), (1, 0), (0, -1), (0, 1))], 0) < 0.05 * D
        g = np.zeros((H, W), bool); g[::2, ::2] = True                              # every 2nd pixel
        g &= smooth
        out, moved = D.copy(), False
        sc = self.stats.setdefault("match", {"masks": 0, "matched_points": 0, "removed": 0, "abs_log_scale": []})
        for i in np.unique(ids[keep & (ids > 0)]):
            mf = keep & (ids == i) & g
            sel = inv[lab == i]
            if mf.sum() < self.inst_match or len(sel) < self.inst_match:
                continue
            F, dF, M, nF = P[mf].astype(np.float64), D[mf].astype(np.float64), xyz[sel], Nf[mf].astype(np.float64)
            tree, s = cKDTree(M), 1.0
            for k in self.icp_steps:                              # scale about the camera, trimmed point-to-plane ICP
                Fs = cam + s * (F - cam)
                dist, j = tree.query(Fs, distance_upper_bound=k * s * dF.max())
                ok = dist < k * s * dF
                if ok.sum() < self.inst_match:
                    break
                f, q = ((F[ok] - cam) * nF[ok]).sum(1), ((M[j[ok]] - cam) * nF[ok]).sum(1)
                s = float((f * q).sum() / (f * f).sum())
            else:
                Fs = cam + s * (F - cam)
                dist, j = tree.query(Fs)
                ok = dist < self.tol_rel * s * dF + self.tol_abs
                if ok.mean() < self.match_min:                                      # mostly unmatched: moved / wrong id
                    continue
                ls = np.log(s)
                pts = a[torch.from_numpy(sel[np.unique(j[ok])]).to(self.dev)]
                w_f = 1 / float(np.median(dF)) ** 2
                w_m = float(self.w[pts].median())
                al = w_m / (w_m + w_f)
                ct = torch.from_numpy(cam).to(self.dev).float()
                self.xyz_g[pts] = ct + (self.xyz_g[pts] - ct) * float(np.exp(-(1 - al) * ls))
                self.w[pts] += w_f
                m = ids == i
                out[m] *= np.exp(al * ls)
                # the id's map points at its own mask pixels, not within tol of the fused frame surface: in front of it
                # (seen through) or less than --layer_band behind it (another layer of the same surface), and observed
                # less reliably than this frame (weight)
                q = sel
                pu, pv = u[q].astype(int), v[q].astype(int)
                on = m[pv, pu] & keep[pv, pu]
                q, pu, pv = q[on], pu[on], pv[on]
                d = out[pv, pu].astype(np.float64)
                zq = Z[q]                                                           # unmatched points did not move
                matched = np.isin(q, sel[np.unique(j[ok])])
                tol = self.tol_rel * d + self.tol_abs
                layer = ~matched & ((zq < d - tol) | ((zq > d + tol) & (zq < d * (1 + self.layer_band))))
                gone = a[torch.from_numpy(q[layer]).to(self.dev)]
                gone = gone[self.w[gone] < w_f]
                self.alive[gone] = False; self.n_removed += len(gone)
                moved = True
                sc["masks"] += 1; sc["matched_points"] += len(pts); sc["removed"] += len(gone)
                sc["abs_log_scale"].append(round(abs(ls), 4))
        return out, moved

    def add(self, t, D, K, c2w, img, new, ids=None):
        """Add the points of the pixels in new, one per voxel; returns them."""
        P = unproject(D, K, c2w)[new]
        sel = voxel_select(P, self.voxel)
        P = P[sel].astype(np.float32)
        self.w[self.N:self.N + len(P)] = torch.from_numpy(1 / np.maximum(D[new][sel], 0.1) ** 2).to(self.dev).float()
        self.xyz.append(P); self.rgb.append(img[new][sel]); self.frm.append(np.full(len(P), t, np.int32))
        self.xyz_g[self.N:self.N + len(P)] = torch.from_numpy(P).to(self.dev)
        self.alive[self.N:self.N + len(P)] = True
        self.N += len(P)
        self.stats["per_frame_added"].append(len(P))
        if self.labels is not None:
            self.labels.add_points(ids[new][sel])
        return P

    def write(self, out, V, smeta, name, n):
        """viewer/meta.json + pcd/ of the alive points, map.npz, stats.json; returns (xyz, frm, live) for the labels."""
        live = self.alive[:self.N].cpu().numpy()
        xyz, rgb, frm = self.xyz_g[:self.N].cpu().numpy()[live], np.concatenate(self.rgb)[live], np.concatenate(self.frm)[live]
        obs, miss = self.obs[:self.N].cpu().numpy()[live], self.miss[:self.N].cpu().numpy()[live]
        (V / "pcd").mkdir(parents=True, exist_ok=True)
        chunks = []
        for k, s in enumerate(range(0, n, CHUNK)):
            e = min(s + CHUNK, n)
            m = (frm >= s) & (frm < e)
            xyz[m].tofile(V / f"pcd/chunk_{k:02d}.xyz"); rgb[m].astype(np.uint8).tofile(V / f"pcd/chunk_{k:02d}.rgb")
            chunks.append({"id": k, "range": [s, e], "owned": [s, e], "n_points": int(m.sum()),
                           "counts": np.searchsorted(frm[m], np.arange(s, e), side="right").tolist()})
        meta = dict(smeta, seq=out.name, chunks=chunks, chunk_size=CHUNK, overlap=0,
                    map={"voxel": self.voxel, "tol": [self.tol_rel, self.tol_abs], "src": name})
        meta["voxel"] = self.voxel
        for i, f in enumerate(meta["frames"]):
            f["chunk"] = i // CHUNK
        json.dump(meta, open(V / "meta.json", "w"))
        np.savez_compressed(out / "map.npz", frame=frm, obs=obs, miss=miss)
        px = self.stats["pixels"]; tot = sum(px.values())
        self.stats.update(n_points=int(live.sum()), n_added=int(self.N), n_removed=int(self.n_removed),
                          pixel_share={k: v / tot for k, v in px.items()},
                          points_seen_again=float((obs > 0).mean()), points_missed=float((miss > 0).mean()))
        json.dump(self.stats, open(out / "stats.json", "w"))
        print(f"{live.sum()} points ({self.N} added, {self.n_removed} removed); pixels " + ", ".join(f"{k} {v / tot:.3f}" for k, v in px.items()), flush=True)
        return xyz, frm, live, chunks


def write_inst3d(out, V, tag, lab, xyz, frm, n, merged_src):
    """viewer/inst3d/<tag> from per-point ids; sam31/<tag>/merged -> merged_src (id maps, for eval_lift3d.py)."""
    d = V / "inst3d" / tag
    d.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(range(0, n, CHUNK)):
        lab[(frm >= s) & (frm < s + CHUNK)].astype(np.uint16).tofile(d / f"chunk_{k:02d}.ids")
    inst = {}
    for j in np.unique(lab[lab > 0]):
        m = lab == j
        f = frm[m]
        inst[int(j)] = {"color": "#%02x%02x%02x" % tuple(color(j)), "n_points": int(m.sum()),
                        "n_frames": int(len(np.unique(f))), "first": int(f.min()), "last": int(f.max()),
                        "center": [round(float(x), 3) for x in xyz[m].mean(0)]}
    json.dump(inst, open(d / "instances.json", "w"))
    json.dump({"labelled_frac": float((lab > 0).mean()), "n_points": len(lab), "n_instances": len(inst)}, open(d / "meta.json", "w"))
    (out / "sam31" / tag).mkdir(parents=True, exist_ok=True)
    link(out / "sam31" / tag / "merged", merged_src)
    idx = V / "inst3d/index.json"
    json.dump(sorted(set(json.load(open(idx)) if idx.exists() else []) | {tag}), open(idx, "w"))
    print(f"inst3d [{tag}]: {(lab > 0).mean() * 100:.0f}% labelled, {len(inst)} instances", flush=True)


def main(args):
    src, out = Path(args.output) / args.name, Path(args.output) / args.out
    for d in ("frames", "da3", "valid_mask.png", "viewer/images", "viewer/depth", "viewer/depth_ds.bin"):
        link(out / d, src / d)
    V = out / "viewer"
    smeta = json.load(open(src / "viewer/meta.json"))
    cf = smeta["cloud_filter"]
    c2w = np.loadtxt(src / "da3/camera_poses.txt").reshape(-1, 4, 4)
    n = len(c2w)
    valid = load_valid_mask(src / "valid_mask.png", 504, 504)
    H = W = 504
    pm = PointMap(args.voxel, args.tol_rel, args.tol_abs, args.carve, labels=bool(args.ids), inst_match=args.inst_match,
                  match_min=args.match_min, layer_band=args.layer_band)
    prompts, p_first = np.zeros((0, 3)), []
    for t in range(n):
        z = np.load(src / f"da3/results_output/frame_{t}.npz")
        D, K = z["depth"], z["intrinsics"]
        keep = cloud_mask(D, z["conf"], valid, cf["conf_coef"], cf["max_depth"])
        ids = None
        if args.ids:
            ids = np.array(Image.open(src / f"sam31/{args.ids}/merged/ids/{t:06d}.png").resize((W, H), Image.NEAREST)).astype(np.int64)
        cls, D = pm.compare(D, K, c2w[t], keep, ids)
        P = pm.add(t, D, K, c2w[t], z["image"], (cls == pm.EMPTY) | (cls == pm.FRONT), ids)
        if args.prompt_tag:
            cand = P[voxel_select(P, args.spacing / 2)].astype(np.float64)
            add = fps_add(prompts, cand, args.spacing)
            prompts = np.concatenate([prompts, add]); p_first += [t] * len(add)
        if t % 100 == 0:
            print(f"frame {t}: +{len(P)} points, {pm.N - pm.n_removed} alive, {pm.n_removed} removed" + (f", {len(prompts)} prompts" if args.prompt_tag else ""), flush=True)

    xyz, frm, live, chunks = pm.write(out, V, smeta, args.name, n)
    if args.ids:
        for tag, lab in ((args.ids, pm.labels.lab), (args.ids + "_first", pm.labels.first)):
            write_inst3d(out, V, tag, lab[live], xyz, frm, n, src / "sam31" / args.ids / "merged")

    if args.prompt_tag:
        d = V / "prompts" / args.prompt_tag
        d.mkdir(parents=True, exist_ok=True)
        p_first = np.array(p_first)
        pch = []
        for ch in chunks:
            s, e = ch["owned"]
            m = (p_first >= s) & (p_first < e)
            prompts[m].astype(np.float32).tofile(d / f"chunk_{ch['id']:02d}.xyz")
            pch.append({"id": ch["id"], "n": int(m.sum()), "counts": np.searchsorted(p_first[m], np.arange(s, e), side="right").tolist()})
        json.dump({"spacing": args.spacing, "online": True, "map": True, "n": len(prompts), "chunks": pch}, open(d / "meta.json", "w"))
        idx = V / "prompts/index.json"
        json.dump(sorted(set(json.load(open(idx)) if idx.exists() else []) | {args.prompt_tag}), open(idx, "w"))
        print(f"{len(prompts)} prompts -> {d}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online", help="source run")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--out", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_map")
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--tol_rel", type=float, default=0.05)
    ap.add_argument("--tol_abs", type=float, default=0.05)
    ap.add_argument("--carve", type=int, default=2, help="remove points seen through this often (0 = never)")
    ap.add_argument("--ids", default="", help="sam31/<tag> of --name whose id maps label the map")
    ap.add_argument("--inst_match", type=int, default=0, help="with --ids: match each instance in 3D with its map points and "
                    "fuse; min points on each side (0 = off)")
    ap.add_argument("--match_min", type=float, default=0.3, help="--inst_match: min share of the mask's points matched")
    ap.add_argument("--layer_band", type=float, default=0.1, help="--inst_match: remove the id's unmatched map points up to "
                    "this x depth behind the frame surface (and all in front of it)")
    ap.add_argument("--prompt_tag", default="", help="also place 3D prompts on the frames' new points")
    ap.add_argument("--spacing", type=float, default=0.10)
    main(ap.parse_args())
