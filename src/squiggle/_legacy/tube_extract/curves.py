"""3D polyline helpers: resampling, spline smoothing, tangents and twist-free frames."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import splev, splprep

from .geometry import perpendicular, unit


def arc_length(path: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])


def resample(path: np.ndarray, step: float) -> np.ndarray:
    """Points every `step` metres along a polyline (linear interpolation)."""
    s = arc_length(path)
    n = max(int(s[-1] / step), 2)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, path[:, j]) for j in range(3)], axis=1)


def smooth(path: np.ndarray, sigma: float, step: float = 0.004) -> np.ndarray:
    """Smoothing cubic spline through noisy nodes (expected node noise `sigma` metres), resampled every `step`."""
    keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-4]
    path = path[keep]
    if len(path) < 5:
        return resample(path, step) if len(path) >= 2 else path
    tck, _ = splprep(path.T, s=len(path) * sigma ** 2, k=3)
    dense = np.array(splev(np.linspace(0.0, 1.0, 800), tck)).T
    return resample(dense, step)


def tangents(path: np.ndarray) -> np.ndarray:
    t = np.gradient(path, axis=0)
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def transport_frames(tang: np.ndarray):
    """Two unit vectors (u, v) perpendicular to each tangent, rotating as little as possible along the path."""
    u = np.empty_like(tang)
    v = np.empty_like(tang)
    cur = perpendicular(tang[0])
    for i, t in enumerate(tang):
        cur = unit(cur - (cur @ t) * t)
        u[i], v[i] = cur, np.cross(t, cur)
    return u, v


def extend_straight(path: np.ndarray, length: float, step: float = 0.004) -> np.ndarray:
    """Points continuing the last tangent of `path` for `length` metres (excludes the last point itself)."""
    tail = unit(path[-1] - path[max(len(path) - 4, 0)])
    return path[-1] + tail * np.arange(step, length, step)[:, None]
