"""Online state-conditioned association on cached SAM masks and world geometry."""
import argparse
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from assoc_dyn import save
from export_viewer import load_valid_mask, unproject


@dataclass
class Track:
    born: int
    last: int
    center: np.ndarray
    extent: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bank: list = field(default_factory=list)
    hits: int = 0
    still: int = 0
    moving: int = 0
    prompts: set = field(default_factory=set)
    voxels: set = field(default_factory=set)


def observations(run, t, cameras, valid, dis, previous):
    with np.load(run / f"da3/results_output/frame_{t}.npz") as z:
        depth, K = z["depth"], z["intrinsics"]
    h, w = depth.shape
    image = cv2.resize(
        cv2.imread(str(run / f"frames/{t:06d}.jpg"), 0), (w, h), interpolation=cv2.INTER_AREA
    )
    xyz = unproject(depth, K, cameras[t])
    ok = valid & (depth > 0) & np.isfinite(xyz).all(2)
    residual = None
    if previous is not None:
        old, K0 = previous
        inv = np.linalg.inv(cameras[t - 1])
        pc = xyz @ inv[:3, :3].T + inv[:3, 3]
        uv = pc[..., :2] / np.maximum(pc[..., 2:], 1e-6)
        uv = uv * [K0[0, 0], K0[1, 1]] + [K0[0, 2], K0[1, 2]]
        y, x = np.ogrid[:h, :w]
        flow = dis.calc(image, old, None)
        flow[..., 0] -= uv[..., 0] - x
        flow[..., 1] -= uv[..., 1] - y
        okflow = (
            ok
            & (pc[..., 2] > 0.05)
            & (uv[..., 0] >= 0)
            & (uv[..., 0] < w)
            & (uv[..., 1] >= 0)
            & (uv[..., 1] < h)
        )
        if np.any(okflow):
            flow -= np.median(flow[okflow], axis=0)
            scale = max(0.5, np.median(np.linalg.norm(flow[okflow], axis=1)))
            residual = flow / scale
    with np.load(run / f"sam_points/sam_v3/frame_{t:06d}.npz") as z:
        lab, uv, idx, feats, q, logits = (
            z[k] for k in ("label", "uv", "idx", "s2", "q", "objscore")
        )
    uv = np.clip(uv.astype(int), [0, 0], [w - 1, h - 1])
    labels_at_prompt = lab[uv[:, 1], uv[:, 0]]
    masks = []
    for j, f in enumerate(feats):
        mask = lab == j + 1
        pts = xyz[1::2, 1::2][(mask & ok)[1::2, 1::2]]
        if len(pts) < 5:
            continue
        center = np.median(pts, axis=0)
        bins = np.floor(pts / 0.05).astype(np.int64) + (1 << 20)
        keys = (bins[:, 0] << 42) | (bins[:, 1] << 21) | bins[:, 2]
        r = None
        if residual is not None and (mask & okflow).sum() >= 30:
            r = float(np.linalg.norm(np.median(residual[mask & okflow], axis=0)))
        f = f.astype(np.float32)
        masks.append(
            dict(
                label=j + 1,
                center=center,
                extent=np.percentile(np.linalg.norm(pts - center, axis=1), 90),
                voxels=set(np.unique(keys).tolist()),
                prompts=set(idx[(labels_at_prompt == j + 1) & (idx >= 0)].tolist()),
                motion=r,
                feature=f / max(np.linalg.norm(f), 1e-6),
                conf=float(q[j]) / (1 + np.exp(-float(logits[j]))),
            )
        )
    return lab, masks, (image, K)


def affinity(m, tr, t, camera):
    dt = t - tr.last
    place = 0.0
    if tr.voxels:
        terms = [len(m["voxels"] & tr.voxels) / max(1, len(m["voxels"]))]
        if m["prompts"]:
            terms.append(len(m["prompts"] & tr.prompts) / len(m["prompts"]))
        place = np.mean(terms)
    pred = 0.0
    if dt <= 10 and 1 / 3 <= m["extent"] / max(0.001, tr.extent) <= 3:
        tol = 0.03 + 0.04 * np.linalg.norm(tr.center - camera) + 0.05 * dt
        d = np.linalg.norm(m["center"] - (tr.center + tr.velocity * dt))
        if d <= tol:
            pred = 1 - 0.5 * d / tol
    if place < 0.3 and not pred:
        return 0.0, ""
    look = max(np.asarray(tr.bank) @ m["feature"])
    if look < (0.65 if m["conf"] >= 0.8 else 0.5):
        return 0.0, ""
    r = m["motion"]
    weight = 0.5 if r is None else np.clip((r - 1) / 4, 0, 1)
    a = (1 - 0.5 * weight) * place if place >= 0.3 else 0.0
    b = (0.5 + 0.5 * weight) * pred
    return 0.65 * max(a, b) + 0.35 * look, "place" if a >= b else "trajectory"


def reidentify(tr, tracks, occupied):
    scores = []
    for oid, other in tracks.items():
        if oid in occupied or other.hits < 3 or other.last >= tr.born:
            continue
        score = (np.asarray(tr.bank) @ np.asarray(other.bank).T).max(axis=1).mean()
        scores.append((score, oid))
    scores.sort(reverse=True)
    if scores and scores[0][0] >= 0.65 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.1):
        return scores[0][1]


class Linker:
    def __init__(self, policy):
        self.policy = policy
        self.tracks = {}
        self.next_id = 1
        self.frames, self.trace = [], []

    def step(self, t, lab, masks, camera):
        ids = [o for o, tr in self.tracks.items() if t - tr.last <= 10 or tr.voxels]
        scores = np.zeros((len(masks), len(ids)))
        source = {}
        for i, m in enumerate(masks):
            for j, oid in enumerate(ids):
                scores[i, j], source[i, j] = affinity(m, self.tracks[oid], t, camera)
        rows, cols = linear_sum_assignment(scores, maximize=True)
        assigned = {i: (ids[j], source[i, j]) for i, j in zip(rows, cols) if scores[i, j] > 0}
        occupied = {v[0] for v in assigned.values()}
        out, trace = {}, {}
        for i, m in enumerate(masks):
            if i in assigned:
                oid, how = assigned[i]
            elif m["conf"] >= 0.8:
                oid, how = self.next_id, "birth"
                self.next_id += 1
                self.tracks[oid] = Track(t, t, m["center"], m["extent"])
            else:
                continue
            tr = self.tracks[oid]
            dt = t - tr.last
            residual = m["motion"]
            within = np.linalg.norm(m["center"] - tr.center) <= 0.03 + 0.04 * np.linalg.norm(
                camera - tr.center
            )
            stable = dt == 1 and within and residual is not None and residual <= 2
            tr.still = tr.still + 1 if stable else 0
            tr.moving = (
                (tr.moving + 1 if dt == 1 else 1) if residual is not None and residual >= 5 else 0
            )
            if dt:
                vel = (m["center"] - tr.center) / dt
                tr.velocity = (
                    vel * min(1.0, 0.3 / max(1e-9, np.linalg.norm(vel)))
                    if dt <= 10
                    else np.zeros(3)
                )
            tr.last, tr.center, tr.extent = t, m["center"], m["extent"]
            tr.hits += 1
            if not tr.bank or (m["conf"] >= 0.8 and max(np.asarray(tr.bank) @ m["feature"]) < 0.9):
                tr.bank = (tr.bank + [m["feature"]])[-16:]
            if tr.hits == 3:
                old = reidentify(tr, self.tracks, occupied)
                if old is not None:
                    prior = self.tracks[old]
                    tr.bank = (prior.bank + tr.bank)[-16:]
                    tr.hits += prior.hits
                    del self.tracks[oid]
                    oid, how = old, "re-id"
                    self.tracks[old] = tr
            occupied.add(oid)
            cleared = False
            if tr.moving >= 2 and tr.voxels:
                tr.voxels.clear()
                tr.prompts.clear()
                cleared = True
            write = self.policy == "all_write" or tr.still >= 2
            if write:
                tr.voxels.update(m["voxels"])
                tr.prompts.update(m["prompts"])
            visible_id = oid if tr.hits >= 3 else 0
            out[m["label"]] = visible_id
            trace[m["label"]] = [
                visible_id,
                how,
                write,
                cleared,
                None if residual is None else round(residual, 2),
            ]
        self.frames.append((lab, out))
        self.trace.append(trace)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    run = args.run
    cameras = np.loadtxt(run / "da3/camera_poses.txt").reshape(-1, 4, 4)
    valid = load_valid_mask(run / "valid_mask.png", 504, 504)
    cv2.setNumThreads(1)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    linkers = [Linker("stable_write"), Linker("all_write")]
    previous = None
    for t in range(len(cameras)):
        lab, masks, previous = observations(run, t, cameras, valid, dis, previous)
        for linker in linkers:
            linker.step(t, lab, masks, cameras[t, :3, 3])
        if t % 100 == 0:
            print(run.name, t, len(cameras), flush=True)
    for linker in linkers:
        save(
            run,
            linker.policy,
            linker.frames,
            linker.trace,
            {"method": "State-conditioned place and trajectory matching", "policy": linker.policy},
        )
        print("SAVED", linker.policy, flush=True)


if __name__ == "__main__":
    main()
