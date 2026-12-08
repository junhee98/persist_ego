"""Online multi-view geometry from the per-frame depth predictions themselves (no rendering of a fused map).

Per frame t (DA3 depth + pose of --name, every 2nd pixel = the grid; all valid pixels are judged, refined and kept as
the view; only the viewer cloud filter's pixels (DA3 confidence) become map points and anchors):
  1 anchors    sparse 3D points (FPS, --spacing apart) placed on newly mapped surface (step 5); the ones frame t sees (depth agrees) are its
               visible anchors
  2 views      the past frames to compare with: --recent fixed offsets (t-1, t-2, t-4, t-8) + the --old frames at least
               --old_gap back that saw the most of frame t's visible anchors (revisits)
  3 judge      frame t's grid points projected into each view and compared with that view's (refined) depth:
                 |z - D_k| <= tol (= --tol_rel x z + --tol_abs)  consistent: the surface was seen before
                 z < D_k - tol                                    the view saw through this place: changed (something new
                                                                  is there now)
               per pixel: known (consistent in >= 1 view) / changed (no view consistent, >= 1 saw through) / new
  4 refine     a known pixel's depth becomes the weighted mean of its own and the consistent views' depths along its ray
               (weight conf / depth^2; a view's weight = the observations fused into that pixel); the views' stored
               depths move the same way (running weighted mean), so earlier views improve with later ones. No per-frame
               scale fit (one-way alignment to earlier depth drifted before)
  4' fix views (--fix) later frames correct a past view's scale, for views predicted by a low-motion DA3 window
               (camera centres spanning < --fix_ext; the start-up bias) only, by frames from wider windows: frame t's points (every 4th grid pixel) projected into
               up to --fix_views past frames >= --fix_gap back that share its anchors (spread evenly in time) give per
               view the median log depth ratio over the cloud-filter pixels within +-30% (a vote only if >= --fix_agree of
               them are within 3% of it); once a view has
               >= --fix_n such votes from frames spanning >= --fix_span with one sign (>= 75%) and |median| >= --fix_min,
               its stored depth is scaled by it (at most --fix_max times; repeated fixes made groups of views correct each
               other back and forth). A biased stretch (e.g. the low-motion start, 6-12%
               too far) is outvoted by the many later, mutually consistent frames; it is never the other way round (new
               frames are not aligned to old ones, which drifted before)
  5 map        cloud-filter pixels not consistent with any view's cloud-filter pixel (new / changed, or seen before only at
               low confidence) add their points (one per --voxel cell), as do pixels seen now --densify x closer than by
               every such view (finer samples of a surface first seen far); a map point stays tied to its
               (frame, pixel), so its final position is that view's final refined depth. A view's map points that frame t
               sees through (projected into frame t, in front of its surface) get a miss, the consistent ones an obs;
               a point missed >= --carve times and more often than seen is removed
Writes output/<out>/: da3/ (camera_poses.txt, chunks.json, results_output/frame_%d.npz with the online refined depth:
image, depth, conf, intrinsics), geom/frame_%06d.npz (cls on the grid 0 invalid / 1 known / 2 new / 3 changed; views;
corr = per view the consistent grid index in that view or -1; pts = map point of each grid pixel born here or -1; anchor
idx / uv visible), geom/map.npz (per point: frame, grid pixel, xyz at birth and final, alive, obs, miss), geom/anchors.npz,
geom/stats.json; links frames, valid_mask.png.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from export_viewer import cloud_mask, load_valid_mask, voxel_select
from map_fuse import fps_add

PERSIST_EGO = Path(__file__).resolve().parents[1]
S, G = 504, 252                                       # image and grid size (grid pixel j <-> image pixel 2j + 1)


def link(dst: Path, src: Path):
    if not dst.exists() and not dst.is_symlink():
        os.symlink(src.resolve(), dst)


def project(X, w2c, K):
    """World points (N, 3) -> grid indices (row, col), depth, in-image mask."""
    pc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    u = pc[:, 0] / z.clamp(min=1e-6) * K[0, 0] + K[0, 2]
    v = pc[:, 1] / z.clamp(min=1e-6) * K[1, 1] + K[1, 2]
    c, r = ((u - 1) / 2).round().long(), ((v - 1) / 2).round().long()
    ok = (z > 0.05) & (c >= 0) & (r >= 0) & (c < G) & (r < G)
    return r.clamp(0, G - 1), c.clamp(0, G - 1), z, ok


def main(args):
    src, out = Path(args.output) / args.name, Path(args.output) / args.out
    (out / "da3/results_output").mkdir(parents=True, exist_ok=True); (out / "geom").mkdir(exist_ok=True)
    link(out / "frames", src / "frames"); shutil.copy(src / "valid_mask.png", out / "valid_mask.png")
    shutil.copy(src / "da3/camera_poses.txt", out / "da3/camera_poses.txt"); shutil.copy(src / "da3/chunks.json", out / "da3/chunks.json")
    cf = json.load(open(src / "viewer/meta.json"))["cloud_filter"]
    c2w_all = np.loadtxt(src / "da3/camera_poses.txt").reshape(-1, 4, 4)
    n = len(c2w_all)
    valid = load_valid_mask(src / "valid_mask.png", S, S)
    dev = "cuda"
    c2w = torch.from_numpy(c2w_all).to(dev).float(); w2c = torch.linalg.inv(c2w)
    D = torch.zeros((n, G, G), device=dev)            # per view: refined depth on the grid (0 = not used)
    W = torch.zeros((n, G, G), device=dev)            # per view: weight of the observations fused into it
    Ks = torch.zeros((n, 3, 3), device=dev)
    pts_of = torch.full((n, G, G), -1, dtype=torch.long, device=dev)      # map point born at (view, pixel)
    cov = torch.zeros((n, G, G), dtype=torch.bool, device=dev)            # (view, pixel) is on the map (cloud filter)
    obs, miss = [], []                                # per map point (lists of tensors, concatenated at the end)
    birth = []                                        # (frame, flat pixel, xyz)
    anchors, a_first = np.zeros((0, 3)), []
    a_frames = []                                     # per anchor: frames that saw it (for picking old views)
    gr, gc = np.mgrid[0:G, 0:G]
    uu, vv = torch.from_numpy(2 * gc + 1).to(dev).float(), torch.from_numpy(2 * gr + 1).to(dev).float()
    stats = {"known": 0, "new": 0, "changed": 0, "carved": 0, "views_old": [], "fixes": []}
    votes, fixed = {}, {}                             # --fix: view -> [(frame, median log ratio)], fixes so far
    ext = np.full(n, np.inf)                          # camera extent of the DA3 window that predicted each frame
    rj = src / "da3/run.json"
    if args.fix and rj.exists():
        run_info = json.load(open(rj)); cc = c2w_all[:, :3, 3]
        for stp in run_info["steps"]:
            a, b = stp["new"]
            lo = max(0, a - (run_info.get("span") or run_info["window"]))
            ext[a:b + 1] = np.linalg.norm(np.ptp(cc[lo:b + 1], 0))
    n_pts = 0
    obs_t = torch.zeros(0, dtype=torch.int32, device=dev); miss_t = torch.zeros(0, dtype=torch.int32, device=dev)
    alive_t = torch.zeros(0, dtype=torch.bool, device=dev)
    t0 = time.time()
    for t in range(n):
        z = np.load(src / f"da3/results_output/frame_{t}.npz")
        Dfull, conf, K = z["depth"], z["conf"], z["intrinsics"]
        keep = cloud_mask(Dfull, conf, valid, cf["conf_coef"], cf["max_depth"])
        d = torch.from_numpy(Dfull[1::2, 1::2].copy()).to(dev).float()
        ok_t = torch.from_numpy((valid & (Dfull > 0))[1::2, 1::2].copy()).to(dev)       # judged, refined, stored
        keep_t = torch.from_numpy(keep[1::2, 1::2].copy()).to(dev).view(-1)              # cloud filter: map + anchors
        cn = torch.from_numpy((conf / max(conf[valid & (Dfull > 0)].mean(), 1e-6))[1::2, 1::2].copy()).to(dev).float()
        Kt = torch.from_numpy(K).to(dev).float(); Ks[t] = Kt
        X = (torch.stack([(uu - Kt[0, 2]) / Kt[0, 0], (vv - Kt[1, 2]) / Kt[1, 1], torch.ones_like(uu)], -1) * d[..., None]) \
            @ c2w[t, :3, :3].T + c2w[t, :3, 3]                                    # grid points (G, G, 3)
        Xf, okf, df = X.view(-1, 3), ok_t.view(-1), d.view(-1)
        w_t = (cn / d.clamp(min=0.1) ** 2).view(-1) * okf
        tol = args.tol_rel * df + args.tol_abs
        # 1 visible anchors (depth agrees)
        a_idx, a_uv = np.zeros(0, int), np.zeros((0, 2))
        if len(anchors):
            A = torch.from_numpy(anchors).to(dev).float()
            r, c, za, ina = project(A, w2c[t], Kt)
            da = d[r, c]
            vis = ina & ok_t[r, c] & ((za - da).abs() <= args.tol_rel * da + args.tol_abs)
            a_idx = torch.nonzero(vis)[:, 0].cpu().numpy()
            pc = A[vis] @ w2c[t, :3, :3].T + w2c[t, :3, 3]
            a_uv = torch.stack([pc[:, 0] / pc[:, 2] * Kt[0, 0] + Kt[0, 2], pc[:, 1] / pc[:, 2] * Kt[1, 1] + Kt[1, 2]], 1).cpu().numpy()
        # 2 views
        views, fix_views = [t - o for o in args.recent if t - o >= 0], []
        if len(a_idx) and t > min(args.old_gap, args.fix_gap):
            fr = np.concatenate([a_frames[i] for i in a_idx])
            cnt = np.bincount(fr, minlength=t + 1)[:t]
            cnt_old = cnt.copy(); cnt_old[max(0, t - args.old_gap + 1):] = 0
            old = [int(k) for k in np.argsort(-cnt_old)[:args.old] if cnt_old[k] >= args.old_min]
            views += [k for k in old if k not in views]
            stats["views_old"].append(len(old))
            if args.fix and ext[t] >= args.fix_ext:     # voters: past frames sharing anchors, spread evenly in time
                cand = np.flatnonzero(cnt[:max(0, t - args.fix_gap + 1)] >= args.old_min)
                cand = cand[ext[cand] < args.fix_ext]   # only views from low-motion windows (unreliable DA3 scale)
                if len(cand):
                    fix_views = sorted(set(cand[np.linspace(0, len(cand) - 1, min(args.fix_views, len(cand))).round().astype(int)].tolist()))
        # 3 judge (t -> views) and 4 refine
        cons_any = torch.zeros_like(okf); thr_any = torch.zeros_like(okf)
        near_k = torch.full_like(df, float("inf"))      # nearest consistent view's depth of this point
        covered = torch.zeros_like(okf)                 # consistent with a view pixel that is on the map
        num = w_t * df; den = w_t.clone()
        corr = np.full((len(views), G * G), -1, np.int32)
        for vi, k in enumerate(views):
            r, c, zk, ink = project(Xf, w2c[k], Ks[k])
            q = r * G + c
            Dk = D[k].view(-1)[q]
            m = okf & ink & (Dk > 0)
            tk = args.tol_rel * zk + args.tol_abs
            cons = m & ((zk - Dk).abs() <= tk)
            thr = m & (zk < Dk - tk)
            cons_any |= cons; thr_any |= thr
            ck = cons & cov[k].view(-1)[q]                # consistent with a cloud-filter pixel of the view
            near_k = torch.where(ck, torch.minimum(near_k, zk), near_k)
            covered |= ck
            corr[vi][cons.cpu().numpy()] = q[cons].cpu().numpy()
            if args.refine and cons.any():
                # view k's stored point, expressed as a depth along frame t's ray
                Kk = Ks[k]; dk = Dk[cons]
                Xk = torch.stack([(uu.view(-1)[q[cons]] - Kk[0, 2]) / Kk[0, 0], (vv.view(-1)[q[cons]] - Kk[1, 2]) / Kk[1, 1],
                                  torch.ones_like(dk)], -1) * dk[:, None] @ c2w[k, :3, :3].T + c2w[k, :3, 3]
                zt = (Xk @ w2c[t, :3, :3].T + w2c[t, :3, 3])[:, 2]
                wk = W[k].view(-1)[q[cons]]
                num[cons] += wk * zt; den[cons] += wk
                # running mean of view k towards frame t's observation (in view k's depth)
                Wv, Dv = W[k].view(-1), D[k].view(-1)
                acc_n = torch.zeros(G * G, device=dev).index_add_(0, q[cons], w_t[cons] * zk[cons])
                acc_w = torch.zeros(G * G, device=dev).index_add_(0, q[cons], w_t[cons])
                hit = acc_w > 0
                Dv[hit] = (Wv[hit] * Dv[hit] + acc_n[hit]) / (Wv[hit] + acc_w[hit]); Wv[hit] += acc_w[hit]
            # map points of view k: obs (consistent) / miss (frame t sees through them: k -> t)
            pk = pts_of[k].view(-1)
            if (pk >= 0).any():
                sel = torch.nonzero(pk >= 0)[:, 0]
                Kk = Ks[k]; dk = D[k].view(-1)[sel]
                Xk = torch.stack([(uu.view(-1)[sel] - Kk[0, 2]) / Kk[0, 0], (vv.view(-1)[sel] - Kk[1, 2]) / Kk[1, 1],
                                  torch.ones_like(dk)], -1) * dk[:, None] @ c2w[k, :3, :3].T + c2w[k, :3, 3]
                r2, c2, z2, in2 = project(Xk, w2c[t], Kt)
                dt = d[r2, c2]; m2 = in2 & ok_t[r2, c2] & (dk > 0)
                t2 = args.tol_rel * dt + args.tol_abs
                obs_t.index_add_(0, pk[sel[m2 & ((z2 - dt).abs() <= t2)]], torch.ones(int((m2 & ((z2 - dt).abs() <= t2)).sum()), dtype=torch.int32, device=dev))
                th2 = m2 & (z2 < dt - t2)
                miss_t.index_add_(0, pk[sel[th2]], torch.ones(int(th2.sum()), dtype=torch.int32, device=dev))
        sub = torch.zeros_like(okf); sub[::4] = True     # --fix votes: every 4th grid pixel
        for k in fix_views:
            r, c, zk, ink = project(Xf[sub], w2c[k], Ks[k])
            q = r * G + c; Dk = D[k].view(-1)[q]
            wide = okf[sub] & keep_t[sub] & ink & (Dk > 0) & cov[k].view(-1)[q]
            wide &= (zk / Dk.clamp(min=1e-6)).log().abs() < np.log(1.3)
            if int(wide.sum()) >= args.fix_px:
                lr = (zk[wide] / Dk[wide]).log(); med_v = lr.median()
                if float(((lr - med_v).abs() < 0.03).float().mean()) >= args.fix_agree:     # one scale for the whole view
                    if args.fix_affine:                 # log z = a + b log D_k (depth-dependent error), least squares
                        x = Dk[wide].log(); y = zk[wide].log(); xm, ym = x.mean(), y.mean()
                        b = float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum().clamp(min=1e-9))
                        b = min(max(b, 0.8), 1.2); a = float(ym - b * xm)
                        votes.setdefault(k, []).append((t, float(med_v), a, b))
                    else:
                        votes.setdefault(k, []).append((t, float(med_v)))
        for k in fix_views:
            vk = votes.get(k, [])
            if len(vk) >= args.fix_n and vk[-1][0] - vk[0][0] >= args.fix_span:
                r = np.array([v[1] for v in vk]); med = float(np.median(r))
                if abs(med) >= args.fix_min and np.mean(np.sign(r) == np.sign(med)) >= 0.75 and fixed.get(k, 0) < args.fix_max:
                    if args.fix_affine:
                        a_ = float(np.median([v[2] for v in vk])); b_ = float(np.median([v[3] for v in vk]))
                        Dv = D[k]; pos = Dv > 0
                        Dv[pos] = torch.exp(a_ + b_ * Dv[pos].log())
                    else:
                        D[k] *= float(np.exp(med))
                    votes[k] = []; fixed[k] = fixed.get(k, 0) + 1
                    stats["fixes"].append((int(k), int(t), round(med, 4)))
        known = okf & cons_any; changed = okf & ~cons_any & thr_any; new = okf & ~cons_any & ~thr_any
        dref = torch.where(known, num / den.clamp(min=1e-9), df) if args.refine else df
        D[t] = (dref * okf).view(G, G); W[t] = w_t.view(G, G)
        if args.carve and len(alive_t):
            gone = alive_t & (miss_t >= args.carve) & (miss_t > obs_t)
            stats["carved"] += int(gone.sum()); alive_t &= ~gone
        stats["known"] += int(known.sum()); stats["new"] += int(new.sum()); stats["changed"] += int(changed.sum())
        # 5 map points + anchors from new / changed pixels
        closer = known & (near_k > args.densify * df) if args.densify else torch.zeros_like(known)
        add_t = keep_t & (~covered | closer)
        cov[t] = keep_t.view(G, G)                       # every cloud-filter pixel is now on the map (added or covered)
        add = add_t.cpu().numpy()
        Xa = (dref[:, None] / df.clamp(min=1e-6)[:, None] * (Xf - c2w[t, :3, 3]) + c2w[t, :3, 3]).cpu().numpy()
        cand = np.flatnonzero(add)
        pts_here = np.full(G * G, -1, np.int64)
        if len(cand):
            s = voxel_select(Xa[cand], args.voxel)
            cand = cand[s]
            pts_here[cand] = n_pts + np.arange(len(cand))
            pts_of[t].view(-1)[torch.from_numpy(cand).to(dev)] = torch.arange(n_pts, n_pts + len(cand), device=dev)
            birth.append((np.full(len(cand), t, np.int32), cand.astype(np.int32), Xa[cand].astype(np.float32)))
            n_pts += len(cand)
            obs_t = torch.cat([obs_t, torch.zeros(len(cand), dtype=torch.int32, device=dev)])
            miss_t = torch.cat([miss_t, torch.zeros(len(cand), dtype=torch.int32, device=dev)])
            alive_t = torch.cat([alive_t, torch.ones(len(cand), dtype=torch.bool, device=dev)])
            P = Xa[np.flatnonzero((keep_t & ~covered).cpu().numpy())]                    # anchors on newly mapped surface
            P = P[voxel_select(P, args.spacing / 2)].astype(np.float64)
            new_a = fps_add(anchors, P, args.spacing)
            if len(new_a):
                anchors = np.concatenate([anchors, new_a]); a_first += [t] * len(new_a)
                a_frames += [np.array([t], int) for _ in range(len(new_a))]
        for i in a_idx:
            a_frames[i] = np.append(a_frames[i], t)
        # outputs of frame t
        ratio = (dref / df.clamp(min=1e-6)).view(G, G).cpu().numpy()
        ratio = np.where(ok_t.cpu().numpy(), ratio, 1.0)
        Dout = Dfull * np.kron(ratio, np.ones((2, 2), np.float32))
        np.savez_compressed(out / f"da3/results_output/frame_{t}.npz", image=z["image"], depth=Dout.astype(np.float32),
                            conf=conf, intrinsics=K)
        cls = np.zeros(G * G, np.uint8)
        cls[known.cpu().numpy()] = 1; cls[new.cpu().numpy()] = 2; cls[changed.cpu().numpy()] = 3
        np.savez_compressed(out / f"geom/frame_{t:06d}.npz", cls=cls.reshape(G, G), views=np.array(views, np.int32), corr=corr,
                            pts=pts_here.astype(np.int32), a_idx=a_idx.astype(np.int32), a_uv=a_uv.astype(np.float32))
        if t % 100 == 0:
            print(f"frame {t}: {len(views)} views, known {known.float().mean():.2f}, new {new.float().mean():.2f}, "
                  f"changed {changed.float().mean():.3f}, {n_pts} points ({int(alive_t.sum())} alive), {len(anchors)} anchors, "
                  f"{(time.time() - t0) / (t + 1):.2f} s/frame", flush=True)
    # final positions: each point from its view's final refined depth
    frm = np.concatenate([b[0] for b in birth]); pix = np.concatenate([b[1] for b in birth]); xyz0 = np.concatenate([b[2] for b in birth])
    Kn = Ks.cpu().numpy(); Dn = D.cpu().numpy(); C = c2w_all
    r, c = pix // G, pix % G
    dd = Dn[frm, r, c]
    ray = np.stack([(2 * c + 1 - Kn[frm, 0, 2]) / Kn[frm, 0, 0], (2 * r + 1 - Kn[frm, 1, 2]) / Kn[frm, 1, 1], np.ones(len(frm))], 1)
    xyz1 = np.einsum("nij,nj->ni", C[frm, :3, :3], ray * dd[:, None]) + C[frm, :3, 3]
    np.savez_compressed(out / "geom/map.npz", frame=frm, pix=pix, xyz_birth=xyz0, xyz=xyz1.astype(np.float32),
                        alive=alive_t.cpu().numpy(), obs=obs_t.cpu().numpy(), miss=miss_t.cpu().numpy())
    np.save(out / "geom/final_depth.npy", Dn.astype(np.float16))                   # views' final refined depth (grid)
    np.savez_compressed(out / "geom/anchors.npz", xyz=anchors.astype(np.float32), first=np.array(a_first, np.int32))
    stats.update(n_points=int(n_pts), alive=int(alive_t.sum()), anchors=len(anchors), sec_per_frame=(time.time() - t0) / n,
                 views_old_mean=float(np.mean(stats["views_old"])) if stats["views_old"] else 0, params=vars(args),
                 n_fixes=len(stats["fixes"]))
    del stats["views_old"]
    json.dump(stats, open(out / "geom/stats.json", "w"), indent=1)
    tot = stats["known"] + stats["new"] + stats["changed"]
    print(f"done: {stats['sec_per_frame']:.2f} s/frame; pixels known {stats['known'] / tot:.3f}, new {stats['new'] / tot:.3f}, "
          f"changed {stats['changed'] / tot:.3f}; {n_pts} points, {int(alive_t.sum())} alive ({stats['carved']} carved), "
          f"{len(anchors)} anchors, {len(stats['fixes'])} view fixes -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online", help="source run (DA3 depth)")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--out", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_mv")
    ap.add_argument("--recent", type=int, nargs="*", default=[1, 2, 4, 8])
    ap.add_argument("--old", type=int, default=4, help="views picked by shared anchors")
    ap.add_argument("--old_gap", type=int, default=16, help="old views are at least this many frames back")
    ap.add_argument("--old_min", type=int, default=5, help="min shared anchors of an old view")
    ap.add_argument("--tol_rel", type=float, default=0.05)
    ap.add_argument("--tol_abs", type=float, default=0.05)
    ap.add_argument("--refine", type=int, default=1, help="multi-view depth refinement (0 = judge only)")
    ap.add_argument("--carve", type=int, default=2, help="remove map points seen through this often (0 = never)")
    ap.add_argument("--fix", type=int, default=0, help="later frames correct past views' scale (step 4')")
    ap.add_argument("--fix_gap", type=int, default=16, help="--fix: votes only from frames this far after the view")
    ap.add_argument("--fix_n", type=int, default=3)
    ap.add_argument("--fix_span", type=int, default=16)
    ap.add_argument("--fix_min", type=float, default=0.02)
    ap.add_argument("--fix_ext", type=float, default=1.0, help="--fix: only views whose DA3 window's camera centres span < "
                    "this (m) are corrected, only by frames from windows spanning >= this (da3/run.json; DA3's scale comes "
                    "from aligning camera centres, unreliable for little motion)")
    ap.add_argument("--fix_agree", type=float, default=0.5, help="--fix: a vote counts if this share of its pixels is within "
                    "3%% of its median (a scale error moves the whole view; a scene change only a part)")
    ap.add_argument("--fix_affine", type=int, default=0, help="--fix: correct log depth by a + b log d (b in [0.8, 1.2]) "
                    "instead of one scale")
    ap.add_argument("--fix_max", type=int, default=1, help="--fix: max fixes per view")
    ap.add_argument("--fix_px", type=int, default=200, help="--fix: min pixels of a vote (every 4th grid pixel)")
    ap.add_argument("--fix_views", type=int, default=24, help="--fix: past frames voted on per frame")
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--densify", type=float, default=1.5, help="add known pixels seen this much closer than before (0 = off)")
    ap.add_argument("--spacing", type=float, default=0.10, help="anchor spacing")
    main(ap.parse_args())
