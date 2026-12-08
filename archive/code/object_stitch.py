"""One object out of the per-frame followed regions of object_move.py: the frames are stitched by matched points.

Per moved object (rest pose = identity, its map points before the first pick-up = the model), per episode:
  refs      the last --refs frames (of the 150) before the pick-up where the model, at its pose (rest, or where it was
            put down), agrees with the depth (>= 300 points, >= 3 frames apart): views with a known pose
then every frame it is followed (dynamic_ids):
  points    SIFT keypoints inside the region, lifted to the world with the depth
  motion    matched (ratio test) against the references and the last --bank posed frames (if none links, all older
            posed frames of the part, a view seen before, e.g. after it was out of sight: >= --min_ref + 3 inliers and
            >= half of the matches); per bank frame one rigid motion from the matches
            (RANSAC over 3-point Kabsch fits, inlier within 2 cm + 1% of the depth, refit on the inliers); the bank frame
            with the most inliers gives the pose (from a posed frame g frames back only if its centre moved
            <= 0.1 + 0.15 g m and it turned <= min(15 g, 40) deg; 2 more inliers when g > 2) (>= --min_ref from a reference, >= --min_inliers from a posed frame;
            else the frame stays unposed and is not used)
  model     the region's points moved back by the pose (into the part's frame) per 2 cm voxel; a voxel joins the model
            (part 0: the rest points) at the frame of its --min_frames-th posed observation, placed by those
            observations (grow: at each frame only what was seen up to then)
  parts     an episode none of whose first --free frames links to the known frames (picked up out of view: the rest
            views do not match) starts a new part whose frame is the world at that frame; it collects its own model.
            Unlinked at the put-down (>= 3 unposed frames up to the end): a new part from the last view, stitched
            backwards over them, so it is parked where it was seen put down
  shown     per part, from its start to the next part's: the model grown up to the frame, at the frame's pose (part 0: identity before the
            first pick-up), the last pose outside the episodes (parked), nothing on unposed frames of an episode

Writes viewer/dynamic/<tag>.json (per object part: pose and model size (grow) per frame from the object's first frame,
path, episodes, posed frames) + <tag>/obj_<id>_<part>.xyz / .rgb (the model, in the order it grew) and poses_<id>_<part>.npy in the move run, and adds <tag> to viewer/dynamic/index.json.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from export_viewer import unproject
from object_move import project

PERSIST_EGO = Path(__file__).resolve().parents[1]


def kabsch(A, B):
    """Rigid M (4x4) with M A ~ B."""
    a, b = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - a).T @ (B - b))
    R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = b - R @ a
    return M


def ransac(A, B, tol, iters=300, rng=np.random.default_rng(0)):
    best = np.zeros(len(A), bool)
    for _ in range(iters):
        i = rng.choice(len(A), 3, replace=False)
        M = kabsch(A[i], B[i])
        inl = np.linalg.norm(A @ M[:3, :3].T + M[:3, 3] - B, axis=1) <= tol
        if inl.sum() > best.sum():
            best = inl
    return (kabsch(A[best], B[best]) if best.sum() >= 3 else None), best


def main(args):
    run = Path(args.output) / args.name
    c2w = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
    n = len(c2w)
    D = run / "viewer/dynamic"
    move = json.load(open(D / f"{args.src}.json"))["objects"]
    sift, bf = cv2.SIFT_create(nfeatures=2000), cv2.BFMatcher(cv2.NORM_L2)
    (D / args.tag).mkdir(exist_ok=True)
    res = []

    def frame(t):
        z = np.load(run / f"da3/results_output/frame_{t}.npz")
        return z["depth"], z["intrinsics"], z["image"]

    for o in move:
        oid, first = o["id"], o["first"]
        P0 = np.fromfile(D / f"{args.src}/obj_{oid}.xyz", np.float32).reshape(-1, 3)
        C0 = np.fromfile(D / f"{args.src}/obj_{oid}.rgb", np.uint8).reshape(-1, 3)
        off, cnt = o["blocks"][0]
        rest, rest_rgb = P0[off:off + cnt].astype(np.float64), C0[off:off + cnt]
        parts = [{"anchor": -1, "start": first, "poses": {}, "obs": []}]   # part 0: the rest frame (model = rest points)
        T, bank, older, posed, tried, prev_end, c0 = np.eye(4), [], [], [], 0, -1, np.median(rest, 0)

        def keyframe(t, mk, Dt, K, img, X):
            if mk.sum() < 200:
                return None
            kp, des = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), mk)
            if des is None or len(kp) < 8:
                return None
            uv = np.array([k.pt for k in kp]).round().astype(int).clip(0, 503)
            d = Dt[uv[:, 1], uv[:, 0]]
            good = d > 0
            return {"t": t, "des": des[good], "X": X[uv[good, 1], uv[good, 0]], "z": d[good]}

        for e in o["episodes"]:
            # references (rest frame only): the last --refs frames before the pick-up where the model agrees with the depth
            cand = []
            for t in range(e["start"] - 1, max(prev_end, e["start"] - 150), -1):
                if len(parts) > 1 or len(cand) >= 3 * args.refs:
                    break
                Dt, K, img = frame(t)
                u, v, z = project(rest @ T[:3, :3].T + T[:3, 3], c2w[t], K)
                ui, vi = np.round(u).astype(int), np.round(v).astype(int)
                ok = (z > 0.05) & (ui >= 0) & (vi >= 0) & (ui < 504) & (vi < 504)
                ok[ok] &= np.abs(Dt[vi[ok], ui[ok]] - z[ok]) <= 0.03 + 0.03 * z[ok]
                if ok.sum() >= 300:
                    mk = np.zeros(Dt.shape, np.uint8); mk[vi[ok], ui[ok]] = 1
                    cand.append((int(ok.sum()), t, cv2.dilate(mk, np.ones((5, 5), np.uint8))))
            refs = []
            for _, t, mk in cand:
                if len(refs) < args.refs and all(abs(t - r["t"]) >= 3 for r in refs):
                    Dt, K, img = frame(t)
                    if (kf := keyframe(t, mk, Dt, K, img, unproject(Dt, K, c2w[t]))) is not None:
                        kf["T"], kf["ref"] = T.copy(), True
                        refs.append(kf)
            ep_posed, ep_tried, tail = 0, 0, []

            def link(kf, t, refs, bank, older):
                """Pose of kf from the best matching known view (refs, then the recent bank, then older views)."""
                best, late = (0, None), False
                for b in refs + bank[::-1] + [None] + older[::-1]:     # older posed frames only when the recent fail
                    if b is None:
                        if best[1] is not None:
                            break
                        late = True
                        continue
                    g = abs(t - b["t"])
                    need = args.min_ref + 3 * late if "ref" in b or late else args.min_inliers + 2 * (g > 2)
                    m = [p for p in bf.knnMatch(kf["des"], b["des"], k=2) if len(p) == 2 and p[0].distance < args.ratio * p[1].distance]
                    if len(m) < need:
                        continue
                    qi, bi = np.array([p[0].queryIdx for p in m]), np.array([p[0].trainIdx for p in m])
                    M, inl = ransac(b["X"][bi], kf["X"][qi], 0.02 + 0.01 * kf["z"][qi])
                    if M is None or inl.sum() < need or inl.sum() <= best[0] or late and inl.mean() < 0.5:
                        continue                                       # (an older view: most matches must agree)
                    if "ref" not in b and (np.linalg.norm(M[:3, :3] @ b["c"] + M[:3, 3] - b["c"]) > 0.1 + 0.15 * g or
                                           np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1))) > min(15 * g, 40)):
                        continue                                       # implausible motion since that frame
                    best = (int(inl.sum()), M @ b["T"])
                return best[1]

            def pose(part, kf, T, t, mk, X, Dt, img):
                """Record T as kf's pose in part; the region's points into the part's frame vote for its model."""
                kf["T"] = T
                sel = (mk > 0) & (Dt > 0)
                kf["c"] = np.median(X[sel], 0)                       # its centre then (motion check)
                posed.append(t)
                part["poses"][t] = T.copy()
                part["start"] = min(part["start"], t)
                Pc = (X[sel] - T[:3, 3]) @ T[:3, :3]
                keys, inv = np.unique(np.floor(Pc / 0.02).astype(np.int64), axis=0, return_inverse=True)
                inv = inv.ravel()
                part["obs"].append((t, keys, np.stack([np.bincount(inv, Pc[:, j]) for j in range(3)], 1),
                                    np.stack([np.bincount(inv, img[sel][:, j].astype(float)) for j in range(3)], 1), np.bincount(inv)))

            for t in range(e["start"], e["end"] + 1):
                mk = (np.array(Image.open(run / f"dynamic_ids/{t:06d}.png")) == oid).astype(np.uint8)
                Dt, K, img = frame(t)
                X = unproject(Dt, K, c2w[t])
                if (kf := keyframe(t, mk, Dt, K, img, X)) is None:
                    continue
                tried += 1; ep_tried += 1
                Tb = link(kf, t, refs, bank, older)
                if Tb is None:
                    if not ep_posed and ep_tried >= args.free and len(kf["X"]) >= 30:
                        # no link to the known frames in --free tries: a new part, its frame = the world at this frame
                        parts.append({"anchor": t, "start": t, "poses": {}, "obs": []})
                        bank, older, Tb = [], [], np.eye(4)
                    else:
                        tail.append((t, kf, mk, X, Dt, img))
                        continue
                tail = []
                T = Tb
                pose(parts[-1], kf, T, t, mk, X, Dt, img)
                ep_posed += 1
                bank = bank + [kf]
                if len(bank) > args.bank:
                    older.append(bank.pop(0))
            # still unlinked when it was put down: a new part from the put-down view, stitched backwards
            if len(tail) >= 3 and tail[-1][0] >= e["end"] - 2:
                t, kf = tail[-1][0], tail[-1][1]
                parts.append({"anchor": t, "start": t, "poses": {}, "obs": []})
                bank, older, T = [], [], np.eye(4)
                for t, kf, mk, X, Dt, img in tail[::-1]:
                    Tb = np.eye(4) if not bank else link(kf, t, [], bank, older)
                    if Tb is None:
                        continue
                    pose(parts[-1], kf, Tb, t, mk, X, Dt, img)
                    bank = bank + [kf]
                    if len(bank) > args.bank:
                        older.append(bank.pop(0))
                bank = sorted(bank + older, key=lambda b: b["t"])[-args.bank:]   # parked at the put-down view: pose I
                older = []
            prev_end = e["end"]
        inside = lambda f: any(e["start"] <= f <= e["end"] for e in o["episodes"])
        for k, part in enumerate(parts):
            # a voxel joins the model at the frame of its --min_frames-th observation, placed by the observations so far
            add, born = np.zeros((0, 3)), np.zeros(0, int)
            if part["obs"]:
                t_ = np.concatenate([np.full(len(o_[1]), o_[0]) for o_ in part["obs"]])
                key = np.concatenate([o_[1] for o_ in part["obs"]])
                ps, cs, cn = (np.concatenate([o_[j] for o_ in part["obs"]]) for j in (2, 3, 4))
                _, vid = np.unique(key, axis=0, return_inverse=True)
                vid = vid.ravel()
                order = np.lexsort((t_, vid))
                vid, t_, ps, cs, cn = vid[order], t_[order], ps[order], cs[order], cn[order]
                rank = np.arange(len(vid)) - np.searchsorted(vid, vid)      # observation number within its voxel
                use = rank < args.min_frames
                full = np.bincount(vid[use], minlength=vid.max() + 1) == args.min_frames
                m = use & full[vid]
                nn = np.bincount(vid[m], cn[m], minlength=len(full))[full]
                add = np.stack([np.bincount(vid[m], ps[m, j], minlength=len(full))[full] for j in range(3)], 1) / nn[:, None]
                col = np.stack([np.bincount(vid[m], cs[m, j], minlength=len(full))[full] for j in range(3)], 1) / nn[:, None]
                born = t_[m & (rank == args.min_frames - 1)]          # vid ascending: one per full voxel, in order
            order = np.argsort(born, kind="stable")
            model = np.concatenate(([rest] if k == 0 else []) + [add[order]])
            rgb = np.concatenate(([rest_rgb] if k == 0 else []) + [col[order].astype(np.uint8) if len(add) else np.zeros((0, 3), np.uint8)])
            born = np.concatenate(([np.full(len(rest), first)] if k == 0 else []) + [born[order]])
            model.astype(np.float32).tofile(D / f"{args.tag}/obj_{oid}_{k}.xyz")
            rgb.tofile(D / f"{args.tag}/obj_{oid}_{k}.rgb")
            # shown from its start to the next part's: posed frames, held outside the episodes, nothing on unposed ones
            end_f = parts[k + 1]["start"] if k + 1 < len(parts) else n
            out, cur, cm = [], (np.eye(4) if k == 0 else None), np.median(model, 0) if len(model) else c0
            for f in range(first, n):
                if part["start"] <= f < end_f and f in part["poses"]:
                    cur = part["poses"][f]
                show = part["start"] <= f < end_f and cur is not None and (f in part["poses"] or not inside(f))
                out.append(np.round(cur.ravel(), 5).tolist() if show else None)
            res.append({"id": oid, "part": k, "anchor": part["anchor"], "color": o["color"], "first": first, "poses": out,
                        "grow": np.searchsorted(born, np.arange(first, n), side="right").tolist(),
                        "episodes": o["episodes"], "posed": sorted(part["poses"]), "n_model": len(model),
                        "centres": [None if q is None else np.round(np.array(q).reshape(4, 4)[:3, :3] @ cm + np.array(q).reshape(4, 4)[:3, 3], 3).tolist() for q in out]})
            np.save(D / f"{args.tag}/poses_{oid}_{k}.npy", np.stack([part["poses"].get(f, np.full((4, 4), np.nan)) for f in range(n)]))
            frame_of = "rest frame" if k == 0 else f"frame of {part['anchor']}"
            print(f"object {oid} part {k} ({frame_of}): posed {len(part['poses'])}, model {len(model)} points ({len(add)} stitched)", flush=True)
        print(f"object {oid}: posed {len(posed)} of {tried} followed frames", flush=True)
    json.dump({"objects": res}, open(D / f"{args.tag}.json", "w"))
    idx = D / "index.json"
    json.dump(sorted(set(json.load(open(idx)) if idx.exists() else []) | {args.tag}), open(idx, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Apartment_release_decoration_skeleton_seq137_crop_gtpose_gtdepth_move")
    ap.add_argument("--output", default=str(PERSIST_EGO / "output"))
    ap.add_argument("--src", default="move", help="object_move.py tag (viewer/dynamic/<src>)")
    ap.add_argument("--tag", default="stitch")
    ap.add_argument("--bank", type=int, default=6, help="posed frames a new frame is matched against")
    ap.add_argument("--ratio", type=float, default=0.8)
    ap.add_argument("--min_inliers", type=int, default=8, help="RANSAC inliers to pose a frame from a posed frame")
    ap.add_argument("--min_ref", type=int, default=12, help="RANSAC inliers to pose a frame from a reference (rest) view")
    ap.add_argument("--refs", type=int, default=3, help="reference views per episode")
    ap.add_argument("--free", type=int, default=10, help="tries without a link to the known frames before a new part")
    ap.add_argument("--min_frames", type=int, default=3, help="posed frames a stitched voxel must be seen in")
    main(ap.parse_args())
