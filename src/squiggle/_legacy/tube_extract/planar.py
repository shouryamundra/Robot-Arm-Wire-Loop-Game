"""Planar-rod refiner: the real rod (STL) lies in one flat plane, so the depth along the traced path must too.

Stereo depth is the weakest axis (a few mm of noise per point, larger at bends and edges), and for a rod whose plane faces the camera
that error shows up as scatter out of the rod's plane. Fit the plane to the traced path (trimmed, so bad stretches do not pull it),
then give every point the depth where its own camera ray crosses that plane. A point keeps its image position, only its depth changes.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .estimates import TubeEstimate


def planar(tube: TubeEstimate, frame=None, donut=None, rounds: int = 3, trim: float = 2.0) -> TubeEstimate:
    if not tube.ok:
        return tube
    pts = tube.centerline
    keep = np.ones(len(pts), bool)
    for _ in range(rounds):                                              # trimmed least squares: refit without the points far off the plane
        centre = pts[keep].mean(axis=0)
        normal = np.linalg.svd(pts[keep] - centre, full_matrices=False)[2][2]
        resid = (pts - centre) @ normal
        keep = np.abs(resid) < max(trim * float(np.sqrt((resid[keep] ** 2).mean())), 1e-3)
    d = float(normal @ centre)
    facing = pts @ normal                                                # n.p: how squarely each camera ray meets the plane
    if np.any(np.abs(facing) < 0.2 * np.linalg.norm(pts, axis=1)):       # the rod's plane is nearly edge-on to the camera: rays do not pin it down
        return replace(tube, quality={**tube.quality, "planar": "skipped: rod plane is edge-on to the camera"})
    fixed = pts * (d / facing)[:, None]                                  # same ray, depth where it crosses the plane
    out = float(np.sqrt(((pts - fixed) ** 2).sum(axis=1).mean()))
    return replace(tube, centerline=fixed, quality={**tube.quality, "planar_correction_rms_mm": round(out * 1e3, 1)})
