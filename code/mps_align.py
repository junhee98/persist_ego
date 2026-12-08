"""DA3 depth aligned to a frame's MPS points (no GT): one scale (median ratio z / d over the points), then a smooth
log-ratio correction, Gaussian-weighted (sigma px) from the points within 10% of that scale.
Scale only, no shift: with the points on a narrow depth range (close-ups) a scale + shift fit is ill-conditioned
(seq137 t=125: s = -15)."""
import numpy as np
from scipy import ndimage


def align(D, K, xyz_c, valid, sigma):
    """D [h, w] aligned to MPS points xyz_c (camera coords) landing on valid pixels with D > 0 -> (depth, points used)."""
    h, w = D.shape; z = xyz_c[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.floor(K[0, 0] * xyz_c[:, 0] / z + K[0, 2] + 0.5); v = np.floor(K[1, 1] * xyz_c[:, 1] / z + K[1, 2] + 0.5)
    ok = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h); u, v, z = u[ok].astype(int), v[ok].astype(int), z[ok]
    ok = valid[v, u] & (D[v, u] > 0); u, v, z = u[ok], v[ok], z[ok]
    if len(z) < 10:
        return np.zeros_like(D), len(z)
    lr = np.log(z / D[v, u]); ls = np.median(lr); inl = np.abs(lr - ls) < 0.1
    acc = np.zeros((h, w)); n = np.zeros((h, w))
    np.add.at(acc, (v[inl], u[inl]), lr[inl] - ls); np.add.at(n, (v[inl], u[inl]), 1)
    W = ndimage.gaussian_filter(n, sigma); corr = np.where(W > 1e-4, ndimage.gaussian_filter(acc, sigma) / np.maximum(W, 1e-6), 0)
    return np.where(valid & (D > 0), D * np.exp(ls + corr), 0), len(z)
