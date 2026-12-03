"""Plane fitting utilities shared by the donut locators."""
from __future__ import annotations

import numpy as np

from .types import BaseFrame


def ransac_plane(X: np.ndarray, thr: float = 0.004, iters: int = 600, seed: int = 0):
    """Dominant plane of (N,3) points: returns (normal, point on plane), refit on the inliers."""
    rng = np.random.default_rng(seed); best = (0, None)
    for _ in range(iters):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(b - a, c - a); k = np.linalg.norm(n)
        if k < 1e-9: continue
        n /= k; d = -n @ a; cnt = (np.abs(X @ n + d) < thr).sum()
        if cnt > best[0]: best = (cnt, (n, d))
    n, d = best[1]; inl = X[np.abs(X @ n + d) < thr]
    c = inl.mean(0); n = np.linalg.svd(inl - c, full_matrices=False)[2][2]
    return n, c


def frame_toward_camera(n, c0) -> BaseFrame:
    """BaseFrame whose up axis points toward the camera (origin), so it also works for a rolled camera."""
    n = np.asarray(n, float)
    if n @ (-np.asarray(c0)) < 0: n = -n
    return BaseFrame.from_normal(n, c0)


def plane_candidates(P: np.ndarray, ok: np.ndarray, n_planes: int = 6, thr: float = 0.004, max_z: float = 2.0):
    """Sequential RANSAC: up to n_planes planes of the scene, largest first, as (BaseFrame, inlier count).
    The base plane is not always the largest (on the D435 recordings a wall is), so callers test every candidate."""
    X = P[ok & (P[..., 2] < max_z)]; rem = np.ones(len(X), bool); out = []
    for k in range(n_planes):
        n, c = ransac_plane(X[rem][::5], thr=thr, iters=800, seed=k)
        inl = (np.abs((X - c) @ n) < 1.5 * thr) & rem
        if inl.sum() < 3000: break
        Y = X[inl]; c = Y.mean(0); n = np.linalg.svd(Y - c, full_matrices=False)[2][2]
        out.append((frame_toward_camera(n, c), int(inl.sum()))); rem &= ~inl
    return out
