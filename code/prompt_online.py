"""3D point prompts placed online: frame by frame, new prompts only where the frame shows surface farther than --spacing
from every existing prompt (incremental farthest-point sampling). Unlike prompt_sample.py (FPS over a whole chunk cloud),
a prompt's position depends only on frames up to the one that created it.

Per frame t: the frame's points with the viewer cloud's filter (valid pixel, depth > 0, conf > frame mean x conf_coef from
viewer/meta.json), one point per --spacing/2 voxel; distance of each to the nearest existing prompt; then repeatedly add
the farthest point while it is >= --spacing away (distances updated within --spacing of each addition: farther ones
stay >= --spacing either way). Prompts keep t as their first
frame. Writes viewer/prompts/<tag>/ in prompt_sample.py's layout (grouped by viewer chunk for display), so
sam_points.py --prompts <tag> uses them unchanged.

With --change <tag> (change_detect.py) the scene may move: pixels that appeared (something moved into free space within
the last few frames) get no prompts, and a prompt seen through (frame depth, nearest in a 5 px window, beyond it by
3 cm + 3%) in --kill frames dies at that frame (its object left); death.npy holds the death frame per prompt (in the
order of the chunk files), and sam_points.py skips dead prompts.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from export_viewer import cloud_mask, load_valid_mask, unproject, voxel_select

PERSIST_EGO = Path(__file__).resolve().parents[1]


class OnlinePrompts:
    """The online prompt state; step(t, z) adds frame t's prompts (and kills seen-through ones)."""
    def __init__(self, run, spacing, change=None, kill=2, feat_src=None, feat_key="pe", lam=0.0, cand_voxel=None,
                 carve=False, carve_rel=0.03, conf_coef=None):
        self.run, self.spacing, self.change, self.kill = Path(run), spacing, change, kill
        self.carve, self.carve_rel = carve or bool(change), carve_rel
        self.feat_src, self.feat_key, self.lam = feat_src, feat_key, lam
        self.cand_voxel = cand_voxel or spacing / 2
        self.pf = np.zeros((0, 256), np.float16)          # feature of each prompt where it was made (feat_src)
        self.vmeta = json.load(open(self.run / "viewer/meta.json"))
        self.cf = dict(self.vmeta["cloud_filter"])
        if conf_coef is not None:                         # prompts may use another confidence filter than the viewer cloud
            self.cf["conf_coef"] = conf_coef
        self.c2w = np.loadtxt(self.run / "da3/camera_poses.txt").reshape(-1, 4, 4)
        self.valid = load_valid_mask(self.run / "valid_mask.png", 504, 504)
        self.pts, self.first = np.zeros((0, 3)), []
        self.death, self.thru = np.zeros(0, np.int64), np.zeros(0, np.int64)

    def alive(self):
        return self.death > 10 ** 9

    def step(self, t, z, allow=None, maps=None):
        """allow: optional (504, 504) bool, pixels that may get new prompts; maps: frame t's feature map [C, g, g]
        (feature-aware FPS without reading feat_src)."""
        c2w, valid = self.c2w, self.valid
        m = cloud_mask(z["depth"], z["conf"], valid, self.cf["conf_coef"], self.cf["max_depth"])
        if allow is not None:
            m &= allow
        if self.change:
            ch = np.load(self.run / "change" / self.change / f"frame_{t:06d}.npz")
            app = ndimage.binary_dilation(ch["appeared"], iterations=2)
            m &= ~np.kron(app, np.ones((2, 2), bool))     # 252 grid -> 504
        if self.carve:
            if len(self.pts):                             # prompts seen through: nothing is there any more
                D, K = z["depth"], z["intrinsics"]
                w2c = np.linalg.inv(c2w[t]); pc = self.pts @ w2c[:3, :3].T + w2c[:3, 3]; zz = pc[:, 2]
                u = np.round(pc[:, 0] / np.maximum(zz, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
                v = np.round(pc[:, 1] / np.maximum(zz, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
                inn = self.alive() & (zz > 0.05) & (u >= 0) & (u < 504) & (v >= 0) & (v < 504)
                inn[inn] &= valid[v[inn], u[inn]]
                Dn = ndimage.minimum_filter(np.where(D > 0, D, np.inf), 5)
                d = np.where(inn, Dn[v.clip(0, 503), u.clip(0, 503)], 0)
                see = inn & np.isfinite(d) & (d > zz + 0.03 + self.carve_rel * zz)
                self.thru += see
                self.death[self.alive() & (self.thru >= self.kill)] = t
        sp = self.spacing
        xyz = unproject(z["depth"], z["intrinsics"], c2w[t])[m].astype(np.float64)
        if self.feat_src or maps is not None:
            return self._step_feat(t, m, xyz, maps)
        cand = xyz[voxel_select(xyz, sp / 2)] if len(xyz) else xyz
        live = self.pts[self.alive()] if len(self.pts) else self.pts
        if len(live) and len(cand):                       # only prompts near this frame's points matter
            lo, hi = cand.min(0) - sp, cand.max(0) + sp
            live = live[np.all((live >= lo) & (live <= hi), 1)]
        d = cKDTree(live).query(cand, distance_upper_bound=sp)[0] if len(live) else np.full(len(cand), np.inf)
        new = []
        tc = cKDTree(cand) if len(cand) else None
        while len(cand) and d.max() >= sp:                # farthest first; a new prompt only lowers distances within
            i = int(d.argmax()); new.append(cand[i])      # --spacing of it below --spacing, which is all that matters
            near = tc.query_ball_point(cand[i], sp)
            d[near] = np.minimum(d[near], np.linalg.norm(cand[near] - cand[i], axis=1))
        if new:
            self.pts = np.concatenate([self.pts, new]); self.first += [t] * len(new)
            self.death = np.concatenate([self.death, np.full(len(new), 2 ** 62, np.int64)])
            self.thru = np.concatenate([self.thru, np.zeros(len(new), np.int64)])
        return len(new)

    def _cos(self, pi, Fc, ci):
        """cosine of prompt features pf[pi] and candidate features Fc[ci], pairwise (on the GPU when there is one)."""
        try:
            import torch
            if torch.cuda.is_available():
                if getattr(self, "_pf_t", None) is None or len(self._pf_t) != len(self.pf):
                    self._pf_t = torch.as_tensor(self.pf, device="cuda")
                fc = torch.as_tensor(Fc, device="cuda", dtype=torch.float32)
                a = self._pf_t[torch.as_tensor(pi, device="cuda")]; b = fc[torch.as_tensor(ci, device="cuda")]
                return (a.float() * b).sum(1).cpu().numpy()
        except ImportError:
            pass
        return np.einsum("pc,pc->p", self.pf[pi].astype(np.float32), Fc[ci])

    def _step_feat(self, t, m, xyz, M=None):
        """Feature-aware FPS: distance = 3D distance + lam * (1 - cosine of the SAM image features at the two points);
        a candidate (--cand_voxel grid) is covered by a prompt within --spacing of it in that distance. Uniform surfaces
        get prompts --spacing apart, points that look different from every nearby prompt get their own."""
        sp, lam = self.spacing, self.lam
        if not len(xyz):
            return 0
        if M is None:
            M = np.load(self.run / "sam_points" / self.feat_src / f"frame_{t:06d}_maps.npz")[self.feat_key]
        M = np.asarray(M, np.float32)
        g = M.shape[1]
        vv, uu = np.nonzero(m)
        sel = voxel_select(xyz, self.cand_voxel)
        cand = xyz[sel]
        Fc = M[:, vv[sel] * g // 504, uu[sel] * g // 504].T
        Fc /= np.linalg.norm(Fc, axis=1, keepdims=True) + 1e-6
        live = np.flatnonzero(self.alive()) if len(self.pts) else np.zeros(0, int)
        if len(live):
            lo, hi = cand.min(0) - sp, cand.max(0) + sp
            live = live[np.all((self.pts[live] >= lo) & (self.pts[live] <= hi), 1)]
        d = np.full(len(cand), np.inf)
        if len(live):                                     # nearest prompts within --spacing (up to 32), all at once
            P = self.pts[live]
            dist, nb = cKDTree(P).query(cand, k=min(32, len(P)), distance_upper_bound=sp)
            dist, nb = dist.reshape(len(cand), -1), nb.reshape(len(cand), -1)
            ci, ki = np.nonzero(np.isfinite(dist))        # only the real (candidate, prompt) pairs within --spacing
            jd = dist[ci, ki] + lam * (1 - self._cos(live[nb[ci, ki]], Fc, ci))
            np.minimum.at(d, ci, jd)
        new = []
        tc = cKDTree(cand)
        while d.max() >= sp:                              # farthest first in the joint distance
            i = int(d.argmax()); new.append(i)
            near = np.array(tc.query_ball_point(cand[i], sp), int)
            d[near] = np.minimum(d[near], np.linalg.norm(cand[near] - cand[i], axis=1) + lam * (1 - Fc[near] @ Fc[i]))
        if new:
            self.pts = np.concatenate([self.pts, cand[new]]); self.first += [t] * len(new)
            self.pf = np.concatenate([self.pf, Fc[new].astype(np.float16)])
            self.death = np.concatenate([self.death, np.full(len(new), 2 ** 62, np.int64)])
            self.thru = np.concatenate([self.thru, np.zeros(len(new), np.int64)])
        return len(new)

    def save(self, tag):
        first, pts, death = np.array(self.first), self.pts, self.death
        V = self.run / "viewer"
        out = V / "prompts" / tag
        out.mkdir(parents=True, exist_ok=True)
        chunks = []
        dead = []
        for ch in self.vmeta["chunks"]:                    # group by the viewer chunk owning the first frame (display)
            s, e = ch["owned"]
            sel = (first >= s) & (first < e)
            pts[sel].astype(np.float32).tofile(out / f"chunk_{ch['id']:02d}.xyz")
            dead.append(death[sel])
            counts = np.searchsorted(first[sel], np.arange(s, e), side="right").tolist()
            chunks.append({"id": ch["id"], "n": int(sel.sum()), "counts": counts})
        json.dump({"spacing": self.spacing, "online": True, "n": len(pts), "chunks": chunks, "change": self.change,
                   "dead": int((death <= 10 ** 9).sum())}, open(out / "meta.json", "w"))
        if self.carve:
            np.save(out / "death.npy", np.concatenate(dead))
        idx_path = V / "prompts" / "index.json"
        json.dump(sorted(set(json.load(open(idx_path)) if idx_path.exists() else []) | {tag}), open(idx_path, "w"))
        print(f"{len(pts)} prompts -> {out}")


def main(args):
    run = Path(args.output) / args.name
    op = OnlinePrompts(run, args.spacing, args.change, args.kill, args.feat_src, args.feat_key, args.lam, args.cand_voxel,
                       args.carve, args.carve_rel)
    for t in range(len(op.c2w)):
        n = op.step(t, np.load(run / f"da3/results_output/frame_{t}.npz"))
        if t % 100 == 0:
            print(f"frame {t}: +{n} prompts, {len(op.pts)} total, {(~op.alive()).sum()} dead", flush=True)
    op.save(args.tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--spacing", type=float, default=0.10, help="minimum distance between prompts (m)")
    ap.add_argument("--tag", default="online10cm")
    ap.add_argument("--change", default=None, help="change_detect.py tag: no prompts on appeared pixels, seen-through prompts die")
    ap.add_argument("--feat_src", default=None, help="feature-aware FPS: sam_points/<feat_src>/frame_%%06d_maps.npz (sam_points.py --save_emb)")
    ap.add_argument("--feat_key", default="pe", choices=["pe", "s2"])
    ap.add_argument("--lam", type=float, default=0.3, help="feature-aware FPS: metres per unit of (1 - cosine)")
    ap.add_argument("--cand_voxel", type=float, default=None, help="candidate grid (m; default spacing / 2)")
    ap.add_argument("--carve", action="store_true", help="prompts seen through in --kill frames die (no --change needed)")
    ap.add_argument("--carve_rel", type=float, default=0.03, help="--carve: relative depth margin (DA3: 0.06)")
    ap.add_argument("--kill", type=int, default=2, help="--change: frames seen through before a prompt dies")
    main(ap.parse_args())
