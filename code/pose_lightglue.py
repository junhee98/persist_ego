"""Pose backend for mv_move.py (--pose lightglue): SuperPoint keypoints in the (dilated) region, LightGlue matching, PnP-RANSAC.
  ref       SuperPoint on the view, keypoints in the region with refined depth lifted to canonical points (Ti); the
            reference keeps its features (GPU) for matching
  estimate  SuperPoint keypoints in the region (no depth needed) matched to every reference by LightGlue; each current
            keypoint keeps its first match; PnP-RANSAC (--reproj px) on the 2D-canonical 3D matches gives T if >= 10 inliers
            (>= 25%); hold: if the previous pose (the newest reference's, kept with it) explains >= 90% as many of the
            matches (--reproj), it is returned unchanged (DA3 depth noise makes poses of a still object jitter by ~2 cm,
            which mv_move.py's stillness test, < 2 cm / 3 deg per step, reads as motion)
"""

import cv2
import numpy as np
import torch
from lightglue import LightGlue, SuperPoint

from mv_move import S, apply


class Backend:
    def __init__(self, args):
        self.args, self.dev = args, torch.device("cuda")
        self.ext = SuperPoint(max_num_keypoints=None, detection_threshold=0.002).eval().to(self.dev)
        self.lg = LightGlue(features="superpoint").eval().to(self.dev)

    @torch.inference_mode()
    def feats(self, img, mask):
        """SuperPoint keypoints in the dilated region (504 image): uv (N, 2) and the LightGlue feature dict."""
        x = torch.from_numpy(img).to(self.dev).permute(2, 0, 1).float()[None] / 255
        f = self.ext.extract(x, resize=None)
        uv = f["keypoints"][0].cpu().numpy()
        mk = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        ui, vi = np.clip(np.round(uv[:, 0]).astype(int), 0, S - 1), np.clip(np.round(uv[:, 1]).astype(int), 0, S - 1)
        return uv, ui, vi, f, np.flatnonzero(mk[vi, ui])

    @staticmethod
    def sub(f, idx):
        i = torch.as_tensor(idx, device=f["keypoints"].device)
        return {"keypoints": f["keypoints"][:, i], "descriptors": f["descriptors"][:, i], "image_size": f["image_size"]}

    def ref(self, img, D, K, c2w, mask, Ti):
        uv, ui, vi, f, keep = self.feats(img, mask)
        keep = keep[D[vi[keep], ui[keep]] > 0]
        if len(keep) < 8:
            return None
        d, p = D[vi[keep], ui[keep]], uv[keep]
        cam = np.stack([(p[:, 0] - K[0, 2]) / K[0, 0], (p[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(p))], 1) * d[:, None]
        return self.sub(f, keep), apply(Ti @ c2w, cam), Ti

    @torch.inference_mode()
    def estimate(self, img, D, K, c2w, mask, refs):
        uv, _, _, f, keep = self.feats(img, mask)
        if len(keep) < 8:
            return None, 0
        cur, uv = self.sub(f, keep), uv[keep]
        pts2, pts3, used = [], [], set()
        for rf, rX, _ in refs:
            m = self.lg({"image0": cur, "image1": rf})["matches"][0].cpu().numpy()
            for a, b in m:
                if a not in used:
                    used.add(a); pts2.append(uv[a]); pts3.append(rX[b])
        if len(pts2) < 8:
            return None, 0
        pts2, pts3, K = np.array(pts2, np.float64), np.array(pts3, np.float64), K.astype(np.float64)
        ok, rv, tv, inl = cv2.solvePnPRansac(pts3, pts2, K, None,
                                             reprojectionError=self.args.reproj, iterationsCount=500, confidence=0.999)
        if not ok or inl is None or len(inl) < 10 or len(inl) < 0.25 * len(pts2):
            return None, 0 if inl is None else len(inl)
        M = np.eye(4); M[:3, :3] = cv2.Rodrigues(rv)[0]; M[:3, 3] = tv[:, 0]     # camera-from-canonical
        Tp = np.linalg.inv(refs[-1][2])                                         # previous pose
        n_prev = self.inliers(np.linalg.inv(c2w) @ Tp, pts3, pts2, K)
        return (Tp, n_prev) if n_prev >= 0.9 * self.inliers(M, pts3, pts2, K) else (c2w @ M, len(inl))

    def inliers(self, M, X, uv, K):
        P = apply(M, X) @ K.T
        return int(((P[:, 2] > 0) & (np.linalg.norm(P[:, :2] / P[:, 2:3] - uv, axis=1) < self.args.reproj)).sum())
