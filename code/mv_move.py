"""Moved objects on the multi-view pipeline (mv_geom.py + sam_text.py + mv_assoc.py), causal, two ways to start a move:
  --start geom   object level, no body cue: a linked object whose region left its own 3D model (median distance of its
                 points to the model > --tau) on pixels mv_geom.py judged changed (>= --min_changed: a past view saw
                 through there) for --k frames; or, unseen, its model seen through where it was (vacated, >= --vac of its
                 >= --vac_min testable points, --vac_k frames; only model voxels seen in >= 3 frames and from the
                 camera's side): it is missing until a region that appeared (changed >= 0.5) matches its
                 appearance (DINOv3 >= --reid) - moves nobody saw (out of view, someone else) included
  --start hand   the wearer's body (sam_text.py's person / hand region) touches the region (7 px) while it leaves its model
                 or lies on changed pixels, for --k frames (comparison; moves out of view are missed)
Objects wider than --max_extent (walls, floors, big furniture) never start a move.
Per frame t, regions = the linked ids (sam31/<ids>/merged, >= 400 px; outside the body) with their points (refined depth),
changed share, DINOv3 feature (mean of the patches it covers) and distance to the object's model.
  model     a static object's points (2 cm voxels) and appearance prototype grow from its regions that agree with it
  follow    a moving object takes the region (not explained by a static model) near its last centre (0.6 m + 0.3 m per unseen
            frame, or that centre carried with the camera; <= 3 m) with the best cosine to its feature bank (prototype +
            last 20), >= --link; unseen --lost frames: lost, then searched in every appeared region at >= --reid
  6DoF      per object a canonical frame (the world at its first rest) and pose T: at a move start the canonical model is
            its stable rest model (voxels seen >= 3 frames) and the references are its last 3 static views (SIFT + world
            points); per followed frame SIFT in the region is matched to the references (ratio --ratio) and PnP-RANSAC
            (--reproj px) gives T if >= 10 inliers (>= 25%) and the motion is plausible (< 0.5 m, < 30 deg per frame);
            DA3 puts a moving object 20-50% too far (at rest ~1%) but keeps its shape: per posed frame its depth is scaled by
            the median ratio to the model rendered at T (residual ~1 cm) and grows the model (voxels seen in >= 3 posed frames); the frame
            adds a reference (last 5; with its DA3 depth, better for PnP); shown = the model at T (unposed frames: the region's
            points); stillness = pose steps < 2 cm / 3 deg when posed or the region's centre < 3 cm
  put-down  centre still (< 3 cm per frame) for --k_end frames (hand: and not touched): its points are its model there;
            the ids the linking gave its regions while moving are aliases of it from then on (a later move of it is the
            same object)
The map: the points mv_geom.py added on followed pixels or within --clear of the shown object, on the object's pixels in
the frames it was not followed from --back before a move to its end (and in such gaps within --clear of what was shown
of it 5 frames around), and the moved objects' rest points are left out.
The surface a moved object uncovers is filled in from the first --fill_n views of its rest place after it left (pixels
in the rest model's footprint behind it; id of the nearest map point).
Also writes viewer/dynamic/<tag>_pose.json + poses_<id>_0.npy / obj_<id>_0.xyz (eval_move.py --stitch <tag>_pose).
Writes output/<out>/ (links to --name), dynamic_ids/%06d.png (followed object per pixel, eval_move.py), objects.json,
viewer (pcd + inst3d without those points) and viewer/dynamic/<tag>.json + <tag>/obj_<id>.xyz / .rgb (object_move.py's layout).
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from export_sam31_viewer import color
from export_viewer import load_valid_mask, unproject, voxel_select

PERSIST_EGO = Path(__file__).resolve().parents[1]
S, G = 504, 252


def link(dst, src):
    if not dst.exists() and not dst.is_symlink():
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(Path(src).resolve(), dst)


class Obj:
    def __init__(self, oid, t):
        self.id, self.first, self.state = oid, t, "static"
        self.model, self.tree, self.proto, self.n_proto = np.zeros((0, 3)), None, None, 0
        self.keys, self.acc, self.rgb = np.zeros(0, np.int64), np.zeros((0, 10)), np.zeros((0, 3), np.uint8)
        self.ev, self.vac, self.still, self.unseen = 0, 0, 0, 0
        self.bank, self.centre, self.cam, self.episodes = [], None, None, []
        self.blocks, self.colors, self.show, self.rest, self.rests = [], [], {}, None, []
        self.T, self.posed, self.refs, self.static_obs = np.eye(4), {}, [], []   # world-from-canonical pose, PnP refs
        self.C, self.gk, self.gacc, self.ppos = np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 7)), None
        self.Crgb, self.anchor, self.old_refs, self.reo = np.zeros((0, 3), np.uint8), None, [], 0
        self.part, self.parts, self.rest_ok = 0, [], True   # canonical frames (parts) so far; pose at the last put-down known

    def new_part(self, why):
        """The pose chain is broken (rest pose unknown): a new canonical frame (the world at its next rest / first view)."""
        print(f"  new part {self.id}.{self.part + 1}: {why}", flush=True)
        self.parts.append({"anchor": self.anchor, "posed": self.posed, "X": self.canon_model()})
        self.part, self.T, self.posed, self.anchor, self.old_refs = self.part + 1, np.eye(4), {}, None, []

    def grow(self, X, f, cam, rgb=None, cap=20000):
        """Add a region's points: 2 cm voxels with their mean point, the frames that saw them (once per frame) and the mean
        direction they were seen from; the appearance prototype is the mean of the regions' features."""
        k = np.floor(X / 0.02).astype(np.int64) + (1 << 20)
        k = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
        uk, inv = np.unique(k, return_inverse=True)
        cnt1 = np.bincount(inv); xs = np.stack([np.bincount(inv, X[:, i]) for i in range(3)], 1) / cnt1[:, None]
        vd = cam - xs; vd /= np.linalg.norm(vd, axis=1, keepdims=True) + 1e-9
        cs = np.stack([np.bincount(inv, (rgb if rgb is not None else np.full((len(X), 3), 128))[:, i].astype(float)) for i in range(3)], 1) / cnt1[:, None]
        keys = np.concatenate([self.keys, uk]); acc = np.concatenate([self.acc, np.c_[xs, vd, np.ones(len(uk)), cs]])
        self.keys, inv = np.unique(keys, return_inverse=True)
        self.acc = np.stack([np.bincount(inv, acc[:, i], len(self.keys)) for i in range(10)], 1)
        self.acc[:, 7:] = acc[np.unique(inv, return_index=True)[1], 7:]          # colour: first seen
        if len(self.keys) > cap:                       # keep the most seen voxels
            top = np.argsort(-self.acc[:, 6])[:cap]; self.keys, self.acc = self.keys[top], self.acc[top]
            o = np.argsort(self.keys); self.keys, self.acc = self.keys[o], self.acc[o]
        self.model = self.acc[:, :3] / self.acc[:, 6:7]
        self.rgb = self.acc[:, 7:].astype(np.uint8)
        self.tree = cKDTree(self.model)
        self.proto = f if self.proto is None else (self.proto * self.n_proto + f) / (self.n_proto + 1)
        self.n_proto += 1

    def stable(self, cam, n_min=3):
        """Voxels seen in >= n_min frames, facing cam (seen before from its side)."""
        m = self.acc[:, 6] >= n_min
        vd = self.acc[:, 3:6]
        return self.model[m & (((cam - self.model) * vd).sum(1) > 0)]

    def extent(self):
        return float((np.percentile(self.model, 98, 0) - np.percentile(self.model, 2, 0)).max()) if len(self.model) >= 100 else np.inf

    def dist(self, X):
        return float(np.median(self.tree.query(X[:500], workers=-1)[0])) if self.tree is not None and len(self.model) >= 100 else np.inf

    def canon_model(self, n_min=3, colours=False):
        """Canonical model: the rest model + voxels seen in >= n_min posed frames (scale-corrected depth) (and their colours)."""
        g = self.gacc[self.gacc[:, 3] >= n_min]
        X = np.concatenate([self.C, g[:, :3] / g[:, 3:4]]) if len(g) else self.C
        return (X, np.concatenate([self.Crgb, g[:, 4:].astype(np.uint8)]) if len(g) else self.Crgb) if colours else X

    def grow_canon(self, Xc, rgb):
        k = np.floor(Xc / 0.02).astype(np.int64) + (1 << 20); k = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
        uk, inv = np.unique(k, return_inverse=True); c = np.bincount(inv)
        xs = np.stack([np.bincount(inv, Xc[:, i]) for i in range(3)], 1) / c[:, None]
        cs = np.stack([np.bincount(inv, rgb[:, i].astype(float)) for i in range(3)], 1) / c[:, None]
        keys = np.concatenate([self.gk, uk]); acc = np.concatenate([self.gacc, np.c_[xs, np.ones(len(uk)), cs]])
        self.gk, inv = np.unique(keys, return_inverse=True)
        self.gacc = np.stack([np.bincount(inv, acc[:, i], len(self.gk)) for i in range(7)], 1)
        self.gacc[:, 4:] = acc[np.unique(inv, return_index=True)[1], 4:]

    def block(self, X, rgb):
        self.blocks.append(X.astype(np.float32)); self.colors.append(rgb.astype(np.uint8))
        return len(self.blocks) - 1


def apply(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


SIFT, BF = cv2.SIFT_create(nfeatures=800), cv2.BFMatcher(cv2.NORM_L2)


def sift_obs(img, D, K, c2w, mask):
    """SIFT keypoints of the region (504 image), their descriptors and world points (refined depth)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kp, des = SIFT.detectAndCompute(g, cv2.dilate(mask.astype(np.uint8) * 255, np.ones((5, 5), np.uint8)))
    if des is None or len(kp) < 8:
        return None
    uv = np.array([k.pt for k in kp], np.float32)
    ui, vi = np.clip(np.round(uv[:, 0]).astype(int), 0, S - 1), np.clip(np.round(uv[:, 1]).astype(int), 0, S - 1)
    d = D[vi, ui]; ok = d > 0
    if ok.sum() < 8:
        return None
    cam = np.stack([(uv[ok, 0] - K[0, 2]) / K[0, 0], (uv[ok, 1] - K[1, 2]) / K[1, 1], np.ones(ok.sum())], 1) * d[ok, None]
    return uv[ok], des[ok], apply(c2w, cam)


def pnp(obs, refs, K, c2w, ratio, reproj):
    """Pose (world-from-canonical) of the object from 2D keypoints vs the references' canonical points; or None."""
    uv, des, _ = obs
    pts2, pts3, used = [], [], set()
    for rd, rX in refs:
        for p in BF.knnMatch(des, rd, k=2):
            if len(p) == 2 and p[0].distance < ratio * p[1].distance and p[0].queryIdx not in used:
                used.add(p[0].queryIdx); pts2.append(uv[p[0].queryIdx]); pts3.append(rX[p[0].trainIdx])
    if len(pts2) < 8:
        return None, 0
    ok, rv, tv, inl = cv2.solvePnPRansac(np.array(pts3, np.float64), np.array(pts2, np.float64), K.astype(np.float64), None,
                                         reprojectionError=reproj, iterationsCount=200, confidence=0.99)
    if not ok or inl is None or len(inl) < 10 or len(inl) < 0.25 * len(pts2):
        return None, 0 if inl is None else len(inl)
    M = np.eye(4); M[:3, :3] = cv2.Rodrigues(rv)[0]; M[:3, 3] = tv[:, 0]     # camera-from-canonical
    return c2w @ M, len(inl)


class SiftPnP:
    """Pose backend (--pose sift). Interface of every backend (pose_<name>.py: class Backend(args)):
      ref(img, D, K, c2w, mask, Ti) -> reference of the object seen in this view (Ti: canonical-from-world), or None
      estimate(img, D, K, c2w, mask, refs) -> (T world-from-canonical or None, quality e.g. inliers)
    img: 504x504 RGB, D: refined depth (504), K: intrinsics at 504, mask: the object's region (504 bool)."""
    def __init__(self, args):
        self.args = args

    def ref(self, img, D, K, c2w, mask, Ti):
        ob = sift_obs(img, D, K, c2w, mask)
        return None if ob is None else (ob[1], apply(Ti, ob[2]))

    def estimate(self, img, D, K, c2w, mask, refs):
        ob = sift_obs(img, D, K, c2w, mask)
        return pnp(ob, refs, K, c2w, self.args.ratio, self.args.reproj) if ob is not None else (None, 0)


def backend(args):
    if args.pose == "sift":
        return SiftPnP(args)
    import importlib
    return importlib.import_module(f"pose_{args.pose}").Backend(args)


def render_depth(X, K, c2w, mask, voxel=0.02):
    """Depth of model points X (world) in a view, on the region's pixels: z-buffer, each point splatted over its voxel's
    footprint (min filter of the median footprint); 0 where the model does not cover the region."""
    w2c = np.linalg.inv(c2w); P = apply(w2c, X); P = P[P[:, 2] > 0.05]
    u = np.round(P[:, 0] / P[:, 2] * K[0, 0] + K[0, 2]).astype(int); v = np.round(P[:, 1] / P[:, 2] * K[1, 1] + K[1, 2]).astype(int)
    k = (u >= 0) & (v >= 0) & (u < S) & (v < S)
    Z = np.full((S, S), 1e3, np.float32)
    if k.sum() < 10:
        return np.zeros((S, S), np.float32)
    np.minimum.at(Z, (v[k], u[k]), P[k, 2].astype(np.float32))
    r = int(np.ceil(K[0, 0] * voxel / np.median(P[k, 2]))) | 1
    Z = cv2.erode(Z, np.ones((r, r), np.uint8))
    return np.where(mask & (Z < 1e3), Z, 0).astype(np.float32)


def rot_deg(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A[:3, :3] @ B[:3, :3].T) - 1) / 2, -1, 1))))


def begin(o, src, K, pose, start, args):
    """A move starts: canonical model = the stable rest model in the canonical frame; references = the last 3 static views
    before the motion (geom: >= --ref_gap frames before the detected start; hand: not touched). None (first seen moving):
    fresh() at the first followed view. o.anchor: the frame whose world the canonical frame is (eval_move.py)."""
    # static views >= --ref_gap before the start (hand: untouched) that agree with the rest model (a moving object near a
    # wall can look static in DA3); none: its oldest static views
    cand = [(f, pm) for f, pm, tc, d in o.static_obs if f <= start - args.ref_gap and d <= args.ref_tau
            and not (args.start == "hand" and tc)][-3:] or [(f, pm) for f, pm, *_ in o.static_obs][:3]
    views = []
    for f, pm in cand:
        zf = np.load(src / f"da3/results_output/frame_{f}.npz")
        views.append((zf["image"], zf["depth"], zf["intrinsics"], o.c2w_of[f], np.unpackbits(pm)[:S * S].reshape(S, S).astype(bool)))
    o.old_refs = o.refs
    if not (o.old_refs and views and relocate(o, views, pose, args)) and o.posed and not o.rest_ok and views:
        o.new_part(f"rest pose at {start} unknown")
    Ti = np.linalg.inv(o.T)
    sel = o.acc[:, 6] >= 3 if len(o.acc) and (o.acc[:, 6] >= 3).sum() >= 100 else np.ones(len(o.model), bool)
    o.C, o.Crgb, o.gk, o.gacc = apply(Ti, o.model[sel]), o.rgb[sel], np.zeros(0, np.int64), np.zeros((0, 7))
    o.refs = []
    print(f"  begin {o.id} at {start}: static views {[f for f, *_ in o.static_obs][-8:]}, refs {[f for f, _ in cand]}", flush=True)
    for v in views:
        rf = pose.ref(*v, Ti)
        if rf is not None:
            o.refs.append(rf)
    print(f"  refs {o.id}: {[len(rf[1]) for rf in o.refs]} keypoints", flush=True)
    o.n_rest_refs, o.ppos = len(o.refs), None
    if o.refs and o.anchor is None:
        o.anchor = cand[-1][0]


def relocate(o, views, pose, args):
    """Posed before: the pose of the object at rest again from the previous episode's references (PnP of these views;
    the view with most inliers, >= --relock_in), instead of the pose it was put down with."""
    best = (None, 0)
    for v in views:
        T, n_in = pose.estimate(*v, o.old_refs)
        best = (T, n_in) if T is not None and n_in > best[1] else best
    ok = best[1] >= args.relock_in
    if best[0] is not None:
        print(f"  relocate {o.id}: {best[1]} inliers, change {np.linalg.norm(best[0][:3, 3] - o.T[:3, 3]):.3f} m / {rot_deg(best[0], o.T):.1f} deg {'kept' if ok else 'dropped'}", flush=True)
    if ok:
        o.T, o.rest_ok = best[0], True
    return ok


def fresh(o, r, img, D, K, c2w_t, pose, t):
    """No rest views: the canonical frame is the object at this view (pose o.T kept), its model this region's points."""
    if not (o.old_refs and relocate(o, [(img, D, K, c2w_t, r["mask"])], pose, args)) and o.posed and not o.rest_ok:
        o.new_part(f"first view {t}: rest pose unknown")
    Ti = np.linalg.inv(o.T)
    o.C, o.Crgb, o.gk, o.gacc = apply(Ti, r["X"]), r["rgb"], np.zeros(0, np.int64), np.zeros((0, 7))
    rf = pose.ref(img, D, K, c2w_t, r["mask"], Ti)
    if rf is not None:
        o.refs, o.n_rest_refs, o.ppos = [rf], 1, t
        o.posed[t] = o.T.copy()
        o.anchor = t if o.anchor is None else o.anchor


def main(args):
    O = Path(args.output); src, out = O / args.name, O / args.out
    for d in ("frames", "da3", "geom", "valid_mask.png", "viewer/images", "viewer/depth", "viewer/depth_ds.bin", "sam_text", "describer"):
        link(out / d, src / d)
    link(out / "sam31" / args.ids, src / "sam31" / args.ids)
    (out / "dynamic_ids").mkdir(parents=True, exist_ok=True)
    c2w = np.loadtxt(src / "da3/camera_poses.txt").reshape(-1, 4, 4); n = len(c2w)
    valid = load_valid_mask(src / "valid_mask.png", S, S)
    F = np.load(O / args.feat_run / f"feat3d/{args.feat}/feats.npy", mmap_mode="r")
    pidx = ((np.arange(F.shape[1]) + 0.5) * S / F.shape[1]).astype(int)
    k7 = np.ones((15, 15), np.uint8)
    objs, followed_px, alias = {}, {}, {}            # alias: linked id -> the moved object it is (after a put-down)
    import time
    tm = {"pose": 0.0, "total": 0.0}
    pose = backend(args)
    for t in range(n):
        t_start = time.time()
        z = np.load(src / f"da3/results_output/frame_{t}.npz")
        D, K, img = z["depth"], z["intrinsics"], z["image"]
        X = unproject(D, K, c2w[t]); ok = valid & (D > 0)
        ids = np.array(Image.open(src / f"sam31/{args.ids}/merged/ids/{t:06d}.png").resize((S, S), Image.NEAREST)).astype(np.int64)
        body = np.load(src / f"sam_text/{args.src}/frame_{t:06d}.npz")["ignore"]
        cls = np.kron(np.load(src / f"geom/frame_{t:06d}.npz")["cls"], np.ones((2, 2), np.uint8))
        touch_zone = cv2.dilate(body.astype(np.uint8), k7).astype(bool)
        Ft = np.asarray(F[t], np.float32)
        Obj.c2w_of = c2w
        regs = []
        for L in np.unique(ids[ids > 0]).tolist():
            m = (ids == L) & ok & ~body
            L0, L = L, alias.get(L, L)
            if L != L0 and any(r["L"] == L for r in regs):           # two ids of one object in the frame: merge
                r = next(r for r in regs if r["L"] == L); r["mask"] |= m
                continue
            if m.sum() < 400:
                continue
            f = Ft[m[pidx][:, pidx]] if m[pidx][:, pidx].any() else Ft[np.argmin(np.abs(pidx - np.median(np.nonzero(m)[0]))), np.argmin(np.abs(pidx - np.median(np.nonzero(m)[1])))][None]
            f = f.mean(0); f /= np.linalg.norm(f) + 1e-9
            P = X[m]; sel = np.random.default_rng(t).choice(len(P), min(3000, len(P)), replace=False)
            regs.append({"L": L, "mask": m, "X": P[sel], "rgb": img[m][sel], "c": np.median(P, 0), "feat": f,
                         "ch": float((cls[m] == 3).mean()), "touch": bool((m & touch_zone).any()), "used": False})
        dyn = np.zeros((S, S), np.uint16)
        by_L = {r["L"]: r for r in regs}
        # 1 active objects: follow
        for o in [o for o in objs.values() if o.state in ("moving", "lost")]:
            B = np.stack([o.proto] + o.bank[-20:]) if o.proto is not None else np.stack(o.bank[-20:])
            carried = c2w[t] @ np.linalg.inv(c2w[o.cam]) @ np.r_[o.centre, 1] if o.cam is not None else None
            best, bs = None, -1.0
            for r in regs:
                if r["used"]:
                    continue
                own = objs.get(r["L"])
                static_ok = own is not None and own is not o and own.state == "static" and own.dist(r["X"]) <= args.tau and r["ch"] < args.min_changed
                if static_ok:
                    continue                           # explained by a static object
                if o.state == "lost":
                    if r["ch"] < 0.5 or r["mask"].sum() < 1500:
                        continue
                    thr = args.reid
                else:
                    gate = min(0.6 + 0.3 * o.unseen, 3.0)
                    if np.linalg.norm(r["c"] - o.centre) > gate and (carried is None or np.linalg.norm(r["c"] - carried[:3]) > gate):
                        continue
                    thr = args.link
                s = float((B @ r["feat"]).max())
                if s >= thr and s > bs:
                    best, bs = r, s
            if best is None:
                o.unseen += 1
                if o.state == "moving" and o.unseen > args.lost:
                    o.state = "lost"
                continue
            r = best; r["used"] = True
            if r["L"] != o.id:
                alias[r["L"]] = o.id                 # the id the linking gave it while moving / where it lands
            step = np.linalg.norm(r["c"] - o.centre)
            t_p = time.time()
            if not o.refs:
                fresh(o, r, img, D, K, c2w[t], pose, t)
            T, n_in = pose.estimate(img, D, K, c2w[t], r["mask"], o.refs) if o.refs and o.ppos != t else (None, 0)
            Cm = o.canon_model()
            if T is not None and o.ppos is not None:      # plausible motion since the last pose
                gap = t - o.ppos
                if np.linalg.norm(apply(T, Cm.mean(0)[None]) - apply(o.T, Cm.mean(0)[None])) > 0.5 * gap or rot_deg(T, o.T) > 30 * gap \
                        or gap > args.relock_gap and n_in < args.relock_in:     # after a long gap only a well supported pose
                    T = None
            if T is not None:
                pstep = (np.linalg.norm(apply(T, Cm.mean(0)[None]) - apply(o.T, Cm.mean(0)[None])), rot_deg(T, o.T))
                o.T, o.ppos, o.posed[t] = T, t, T
                Ti = np.linalg.inv(T)
                # DA3 puts a moving object 20-50% too far but keeps its shape: one scale per frame, from the model at T
                nr = pose.ref(img, D, K, c2w[t], r["mask"], Ti)          # PnP references: its DA3 depth works better
                o.refs = o.refs[:o.n_rest_refs] + (o.refs[o.n_rest_refs:] + ([nr] if nr is not None else []))[-5:]
                Dm = render_depth(apply(T, Cm), K, c2w[t], r["mask"]); ov = (Dm > 0) & (D > 0) & r["mask"]
                if ov.sum() >= args.scale_px and n_in >= args.relock_in:            # only well supported poses add to the model
                    Dc = np.where(r["mask"], D * np.median(Dm[ov] / D[ov]), 0).astype(np.float32)
                if ov.sum() >= args.scale_px and n_in >= args.relock_in and np.median(np.abs(Dc[ov] - Dm[ov])) < args.grow_res:
                    mk = r["mask"] & (Dc > 0); Xc = unproject(Dc, K, c2w[t])[mk]; sel_ = np.random.default_rng(t).choice(len(Xc), min(3000, len(Xc)), replace=False)
                    o.grow_canon(apply(Ti, Xc[sel_]), img[mk][sel_])
                Cm, Cc = o.canon_model(colours=True)
                o.show[t] = o.block(apply(T, Cm), Cc)
                still_now = pstep[0] < 0.02 and pstep[1] < 3 or step < 0.03   # a wrong pose must not keep it moving
            else:
                o.show[t] = o.block(r["X"], r["rgb"])
                still_now = step < 0.03
            tm["pose"] += time.time() - t_p
            o.state, o.unseen = "moving", 0
            o.still = o.still + 1 if still_now and not (args.start == "hand" and r["touch"]) else 0
            o.centre, o.cam = r["c"], t
            o.bank.append(r["feat"])
            dyn[r["mask"]] = o.id; followed_px.setdefault(t, np.zeros((S, S), bool))[r["mask"]] = True
            if o.still >= args.k_end:                  # put down
                o.state, o.ev, o.vac = "static", 0, 0
                o.model, o.tree, o.n_proto = np.zeros((0, 3)), None, 0
                o.keys, o.acc = np.zeros(0, np.int64), np.zeros((0, 10))
                for _ in range(3):                     # its rest model: what is seen of it there
                    o.grow(r["X"], r["feat"], c2w[t, :3, 3], r["rgb"])
                if o.ppos is not None and o.ppos >= t - 2:   # shown: the posed model where it lands
                    Cm, Wc = o.canon_model(colours=True); o.show[t] = o.block(apply(o.T, Cm), Wc)
                o.static_obs = []                      # rest views: later views that agree with it
                o.rest_ok = o.ppos is not None and o.ppos >= t - 2
                o.episodes[-1].update(end=t, how="put down")
        # 2 static objects: evidence of a move, model growth, vacancy
        for r in regs:
            if r["used"]:
                continue
            o = objs.get(r["L"])
            if o is None:
                if r["ch"] >= 0.5:
                    continue                           # appeared: no model from it (may be a moving object)
                o = objs[r["L"]] = Obj(r["L"], t)
            if o.state != "static":
                continue
            d = o.dist(r["X"])
            if o.episodes and 0 <= t - o.episodes[-1]["end"] <= args.reopen:   # put down too early: off its new model again
                o.reo = o.reo + 1 if d > args.tau else 0
                if o.reo >= args.k:
                    print(f"  reopen {o.id} at {t} (put down at {o.episodes[-1]['end']})", flush=True)
                    o.episodes[-1].update(end=-1, how="")
                    o.state, o.unseen, o.still, o.centre, o.cam, o.reo = "moving", 0, 0, r["c"], t, 0
                    o.show[t] = o.block(r["X"], r["rgb"]); r["used"] = True
                    dyn[r["mask"]] = o.id; followed_px.setdefault(t, np.zeros((S, S), bool))[r["mask"]] = True
                    continue
            moved = d > args.tau and r["ch"] >= args.min_changed if args.start == "geom" else \
                r["touch"] and (d > args.tau or r["ch"] >= args.min_changed) and np.isfinite(d)
            o.ev = o.ev + 1 if moved and o.extent() <= args.max_extent else 0
            if o.ev >= args.k:
                begin(o, src, K, pose, t - args.k + 1, args)
                o.rest = o.block(o.model, o.rgb); o.rests.append(o.rest)
                [o.show.setdefault(f, o.rest) for f in range(o.first, t)]
                o.episodes.append({"start": t - args.k + 1, "confirmed": t, "end": -1, "how": "", "by": "move" if args.start == "geom" else "touch", "part": o.part})
                o.state, o.unseen, o.still, o.centre, o.cam = "moving", 0, 0, r["c"], t
                o.bank = [r["feat"]]; o.show[t] = o.block(r["X"], r["rgb"]); r["used"] = True
                dyn[r["mask"]] = o.id; followed_px.setdefault(t, np.zeros((S, S), bool))[r["mask"]] = True
            elif not moved and d <= args.tau and r["ch"] < args.min_changed or not np.isfinite(d):
                o.grow(r["X"], r["feat"], c2w[t, :3, 3], r["rgb"])
                o.static_obs = (o.static_obs + [(t, np.packbits(r["mask"]), r["touch"], d if np.isfinite(d) else 0.0)])[-30:]
        if args.start == "geom":                       # vacancy of unseen static objects
            for o in objs.values():
                if o.state != "static" or o.id in by_L or len(o.model) < 100 or o.extent() > args.max_extent:
                    continue
                Ms = o.stable(c2w[t, :3, 3])
                if len(Ms) < args.vac_min:
                    o.vac = 0; continue
                w2c = np.linalg.inv(c2w[t]); P = Ms @ w2c[:3, :3].T + w2c[:3, 3]
                zz = P[:, 2]; u = np.round(P[:, 0] / np.maximum(zz, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
                v = np.round(P[:, 1] / np.maximum(zz, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
                inn = (zz > 0.05) & (u >= 0) & (v >= 0) & (u < S) & (v < S)
                inn[inn] &= ok[v[inn], u[inn]] & ~body[v[inn], u[inn]]
                dd = np.where(inn, D[np.where(inn, v, 0), np.where(inn, u, 0)], 0); tol = 0.05 * zz + 0.05
                agree, through = (inn & (np.abs(dd - zz) <= tol)).sum(), (inn & (dd > zz + tol)).sum()
                o.vac = o.vac + 1 if agree + through >= args.vac_min and through >= args.vac * (agree + through) else 0
                if o.vac >= args.vac_k:
                    begin(o, src, K, pose, t, args)
                    o.rest = o.block(o.model, o.rgb); o.rests.append(o.rest)
                    [o.show.setdefault(f, o.rest) for f in range(o.first, t + 1)]
                    o.episodes.append({"start": t, "confirmed": t, "end": -1, "how": "", "by": "vacated", "part": o.part})
                    o.state, o.unseen, o.still, o.bank, o.centre, o.cam = "lost", 0, 0, [], np.median(o.model, 0), None
        Image.fromarray(dyn).save(out / f"dynamic_ids/{t:06d}.png")
        tm["total"] += time.time() - t_start
        if t % 100 == 0:
            act = [f"{o.id}:{o.state}" for o in objs.values() if o.state != "static"]
            print(f"frame {t}: {len(objs)} objects, active {act}", flush=True)
    # outputs: moved objects
    V = out / "viewer"; d = V / "dynamic" / args.tag; d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("obj_*"):
        f.unlink()                                     # objects of an earlier run
    res = []
    for o in objs.values():                            # an episode counts once the object was followed in it
        rests = set(o.rests)
        fol = [f for f, b in o.show.items() if b not in rests]
        o.episodes = [e for e in o.episodes if any(e["start"] <= f <= (e["end"] if e["end"] >= 0 else n) for f in fol)]
        if not o.episodes:
            o.rest, o.rests = None, []
    for o in objs.values():
        if not o.episodes:
            continue
        last = o.rest if o.rest is not None else 0
        show = []
        for f in range(o.first, n):
            last = o.show.get(f, last); show.append(int(last))
        np.concatenate(o.blocks).tofile(d / f"obj_{o.id}.xyz"); np.concatenate(o.colors).tofile(d / f"obj_{o.id}.rgb")
        cnt = [len(b) for b in o.blocks]
        res.append({"id": int(o.id), "color": "#%02x%02x%02x" % tuple(color(o.id)), "first": int(o.first),
                    "blocks": [[int(a), int(c)] for a, c in zip(np.cumsum([0] + cnt[:-1]), cnt)],
                    "centres": [np.round(np.median(b, 0), 3).tolist() for b in o.blocks], "show": show, "episodes": o.episodes})
        print(f"object {o.id}: " + "; ".join(f"{e['start']}-{e['end']} ({e['by']}, {e['how'] or 'open'})" for e in o.episodes), flush=True)
    json.dump({"objects": res}, open(V / "dynamic" / f"{args.tag}.json", "w"))
    sd = V / "dynamic" / f"{args.tag}_pose"; sd.mkdir(parents=True, exist_ok=True); st = []
    for o in objs.values():
        if not o.episodes:
            continue
        for p, P in enumerate(o.parts + [{"anchor": o.anchor, "posed": o.posed, "X": o.canon_model()}]):
            eps = [e for e in o.episodes if e["part"] == p]
            if not eps:
                continue
            Tp = np.tile(np.eye(4), (n, 1, 1)); last = np.eye(4)
            for f in range(n):
                last = P["posed"].get(f, last); Tp[f] = last
            np.save(sd / f"poses_{o.id}_{p}.npy", Tp); P["X"].astype(np.float32).tofile(sd / f"obj_{o.id}_{p}.xyz")
            st.append({"id": int(o.id), "part": p, "anchor": -1 if P["anchor"] is None else int(P["anchor"]), "posed": sorted(int(f) for f in P["posed"]), "episodes": eps})
            print(f"object {o.id}.{p}: {len(P['posed'])} posed frames, canonical model {len(P['X'])} points", flush=True)
    json.dump({"objects": st}, open(V / "dynamic" / f"{args.tag}_pose.json", "w"))
    print(f"time: {tm['total'] / n:.3f} s/frame, of which 6DoF (SIFT + match + PnP) {tm['pose'] / n:.3f}", flush=True)
    json.dump([args.tag], open(V / "dynamic/index.json", "w"))
    json.dump([{"id": int(o.id), "episodes": o.episodes} for o in objs.values() if o.episodes], open(out / "objects.json", "w"))
    # the map without the points added on followed pixels and the moved objects' rest points
    m = np.load(src / "geom/map.npz"); live = m["alive"]
    frm, pix, xyz = m["frame"][live], m["pix"][live], m["xyz"][live]
    o_ = np.argsort(frm, kind="stable"); frm, pix, xyz = frm[o_], pix[o_], xyz[o_]
    keep = np.ones(len(frm), bool)
    for t, fp in followed_px.items():
        s = np.flatnonzero(frm == t)
        keep[s] &= ~cv2.dilate(fp.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)[2 * (pix[s] // G) + 1, 2 * (pix[s] % G) + 1]
    for o in objs.values():
        rests = set(o.rests)
        for t, b in o.show.items():                    # near what is shown of it while it moves
            if b in rests:
                continue
            s = np.flatnonzero(frm == t)
            if len(s):
                keep[s] &= ~np.isfinite(cKDTree(o.blocks[b]).query(xyz[s], distance_upper_bound=args.clear, workers=-1)[0])
        own = {L for L, a in alias.items() if a == o.id} | {o.id}
        fol = sorted(f for f, b in o.show.items() if b not in rests)
        for e in o.episodes:                           # back-trace + gaps: its pixels in the frames it was not followed, from
            end = e["end"] if e["end"] >= 0 else n - 1  # --back before the start to the end (start..confirmed, lost frames)
            for t in range(max(0, e["start"] - args.back), end + 1):
                s = np.flatnonzero(frm == t)
                if not len(s) or t in fol:
                    continue
                idm = np.array(Image.open(src / f"sam31/{args.ids}/merged/ids/{t:06d}.png").resize((S, S), Image.NEAREST)).astype(np.int64)
                mk = cv2.dilate(np.isin(idm, list(own)).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
                near_rest = np.isfinite(cKDTree(o.blocks[o.rests[0]]).query(xyz[s], distance_upper_bound=0.05, workers=-1)[0]) if o.rests and t < e["start"] else np.zeros(len(s), bool)
                keep[s] &= ~(mk[2 * (pix[s] // G) + 1, 2 * (pix[s] % G) + 1] & ~near_rest)
                near = [f for f in fol if abs(f - t) <= 5]   # in a gap: also near what was shown of it just before / after
                if t >= e["start"] and near:
                    for f in (max([f for f in near if f < t], default=None), min([f for f in near if f > t], default=None)):
                        if f is not None:
                            keep[s] &= ~np.isfinite(cKDTree(o.blocks[o.show[f]]).query(xyz[s], distance_upper_bound=args.clear, workers=-1)[0])
    for o in objs.values():
        for rb, e in zip(o.rests, o.episodes):         # each rest place: points added before that move
            near = np.isfinite(cKDTree(o.blocks[rb]).query(xyz, distance_upper_bound=0.05, workers=-1)[0])
            keep &= ~(near & (frm <= e["start"]))
    smeta = json.load(open(src / "viewer/meta.json"))
    ids3_all = np.concatenate([np.fromfile(src / f"viewer/inst3d/{args.ids}/chunk_{c['id']:02d}.ids", np.uint16) for c in smeta["chunks"]])
    rgb_all = np.concatenate([np.fromfile(src / f"viewer/pcd/chunk_{c['id']:02d}.rgb", np.uint8).reshape(-1, 3) for c in smeta["chunks"]])
    # fill: the surface a moved object uncovers, from the first --fill_n views of its rest place after it left
    tree = cKDTree(xyz[keep]); kept_ids = ids3_all[keep]
    add_x, add_c, add_f, add_i = [], [], [], []
    for o in objs.values():
        for rb, e in zip(o.rests, o.episodes):
            R = o.blocks[rb]; Rc = np.median(R, 0); used = 0
            for f in range(e["start"] + 1, n):
                if used >= args.fill_n:
                    break
                b = o.show.get(f)
                if b is not None and b not in o.rests and np.linalg.norm(np.median(o.blocks[b], 0) - Rc) < 0.3:
                    continue                           # still (nearly) there
                w2c = np.linalg.inv(c2w[f]); P = apply(w2c, R)
                zf = np.load(src / f"da3/results_output/frame_{f}.npz"); Kf = zf["intrinsics"]
                u = np.round(P[:, 0] / np.maximum(P[:, 2], 1e-6) * Kf[0, 0] + Kf[0, 2]).astype(int)
                v = np.round(P[:, 1] / np.maximum(P[:, 2], 1e-6) * Kf[1, 1] + Kf[1, 2]).astype(int)
                inn = (P[:, 2] > 0.05) & (u >= 0) & (v >= 0) & (u < S) & (v < S)
                if inn.mean() < 0.5:
                    continue
                foot = np.zeros((S, S), np.uint8); zr = np.full((S, S), np.inf, np.float32)
                foot[v[inn], u[inn]] = 1; np.minimum.at(zr, (v[inn], u[inn]), P[inn, 2].astype(np.float32))
                foot = cv2.morphologyEx(cv2.dilate(foot, np.ones((7, 7), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
                zr = -cv2.dilate(-np.where(np.isfinite(zr), zr, 1e3).astype(np.float32), np.ones((9, 9), np.uint8))   # nearest rest depth
                Df = zf["depth"]; body_f = np.load(src / f"sam_text/{args.src}/frame_{f:06d}.npz")["ignore"]
                dyn_f = np.array(Image.open(out / f"dynamic_ids/{f:06d}.png")) > 0
                m = foot & valid & (Df > 0) & ~body_f & ~cv2.dilate(dyn_f.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & (Df > zr - 0.05)
                if m.sum() < 200:
                    continue
                Xn = unproject(Df, Kf, c2w[f])[m]; sel = voxel_select(Xn, 0.02)
                Xn, Cn = Xn[sel], zf["image"][m][sel]
                d_, j_ = tree.query(Xn, distance_upper_bound=0.1, workers=-1)
                add_x.append(Xn.astype(np.float32)); add_c.append(Cn); add_f.append(np.full(len(Xn), f, frm.dtype))
                add_i.append(np.where(np.isfinite(d_), kept_ids[np.minimum(j_, len(kept_ids) - 1)], 0).astype(np.uint16)); used += 1
            print(f"object {o.id}: rest place of the move at {e['start']} filled from {used} views", flush=True)
    n_fill = int(sum(len(a) for a in add_x))
    if add_x:
        xyz = np.concatenate([xyz[keep], *add_x]); rgb_all = np.concatenate([rgb_all[keep], *add_c])
        frm2 = np.concatenate([frm[keep], *add_f]); ids3_all = np.concatenate([ids3_all[keep], *add_i])
        o_ = np.argsort(frm2, kind="stable"); xyz, rgb_all, frm, ids3_all = xyz[o_], rgb_all[o_], frm2[o_], ids3_all[o_]
        keep = np.ones(len(frm), bool)
    ids3, rgb = ids3_all, rgb_all
    (V / "pcd").mkdir(parents=True, exist_ok=True); (V / f"inst3d/{args.ids}").mkdir(parents=True, exist_ok=True)
    chunks = []
    for c in smeta["chunks"]:
        s, e = c["range"]; mm = keep & (frm >= s) & (frm < e)
        xyz[mm].astype(np.float32).tofile(V / f"pcd/chunk_{c['id']:02d}.xyz"); rgb[mm].tofile(V / f"pcd/chunk_{c['id']:02d}.rgb")
        ids3[mm].tofile(V / f"inst3d/{args.ids}/chunk_{c['id']:02d}.ids")
        chunks.append(dict(c, n_points=int(mm.sum()), counts=np.searchsorted(frm[mm], np.arange(s, e), side="right").tolist()))
    json.dump(dict(smeta, chunks=chunks, seq=out.name), open(V / "meta.json", "w"))
    for f in ("instances.json", "meta.json"):
        link(V / f"inst3d/{args.ids}/{f}", src / f"viewer/inst3d/{args.ids}/{f}")
    json.dump([args.ids], open(V / "inst3d/index.json", "w"))
    print(f"{len(res)} moved objects; map {keep.sum()} points ({n_fill} filled in at rest places) -> {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_online_hold_mvfix2")
    ap.add_argument("--out", default="")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--ids", default="desc_qwen35_9b_obj", help="mv_assoc.py tag")
    ap.add_argument("--src", default="desc_qwen35_9b", help="sam_text.py tag (body region)")
    ap.add_argument("--feat_run", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_map", help="run with feat3d (same frames)")
    ap.add_argument("--feat", default="dinov3_vitl16")
    ap.add_argument("--start", default="geom", choices=["geom", "hand"])
    ap.add_argument("--tag", default="move")
    ap.add_argument("--tau", type=float, default=0.10, help="region off its model (median point distance, m)")
    ap.add_argument("--min_changed", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--k_end", type=int, default=10, help="put down: still this many frames (held still for a while is not a put-down)")
    ap.add_argument("--vac", type=float, default=0.8, help="vacated: share of the model's testable points seen through")
    ap.add_argument("--vac_min", type=int, default=200, help="vacated: min testable model points")
    ap.add_argument("--vac_k", type=int, default=3, help="vacated: frames running")
    ap.add_argument("--max_extent", type=float, default=1.5, help="objects wider than this (m) do not move (walls, floors, big furniture)")
    ap.add_argument("--link", type=float, default=0.6)
    ap.add_argument("--reid", type=float, default=0.75)
    ap.add_argument("--lost", type=int, default=10)
    ap.add_argument("--pose", default="sift", help="pose backend: sift (here) or pose_<name>.py's Backend")
    ap.add_argument("--ref_gap", type=int, default=10, help="rest references: static views at least this many frames before a move start")
    ap.add_argument("--relock_gap", type=int, default=5, help="unposed this many frames: the next pose needs --relock_in inliers")
    ap.add_argument("--reopen", type=int, default=30, help="frames after a put-down in which leaving the new model again continues the move")
    ap.add_argument("--relock_in", type=int, default=30)
    ap.add_argument("--ref_tau", type=float, default=0.03, help="rest references: views whose region is within this of the rest model (median, m)")
    ap.add_argument("--scale_px", type=int, default=200, help="posed frame: pixels where the model and DA3 overlap to fix its depth scale")
    ap.add_argument("--grow_res", type=float, default=0.02, help="posed frame grows the model if its scaled depth fits the model within this (median, m)")
    ap.add_argument("--ratio", type=float, default=0.8, help="SIFT ratio test")
    ap.add_argument("--reproj", type=float, default=4.0, help="PnP RANSAC reprojection error (px at 504)")
    ap.add_argument("--clear", type=float, default=0.10, help="map points added within this of the shown moving object are left out")
    ap.add_argument("--fill_n", type=int, default=3, help="views of a rest place after the object left used to fill it")
    ap.add_argument("--back", type=int, default=30, help="frames before a confirmed move whose points on its pixels are left out")
    a = ap.parse_args()
    a.out = a.out or f"{a.name}_move_{a.start}"
    main(a)
