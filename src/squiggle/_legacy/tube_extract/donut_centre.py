"""Ring centre from depth with a classical circle fit (no model of the ring's cross-section needed).

The ring is a low raised band on the support surface. Take the depth points near a click that are a few mm to about two ring-heights
above the support plane (the ring, not the tall rod), express them in the plane, and fit a circle to the outer rim (Kasa least squares,
a few trimming rounds). The centre height is half the ring's top height.
"""
from __future__ import annotations

import numpy as np

from .geometry import RING_R, RING_r, perpendicular
from .scene import Frame


def _circle(xy: np.ndarray):
    """Least-squares circle through 2D points: (cx, cy, r)."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(axis=1)
    cx, cy, k = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.array([cx, cy]), float(np.sqrt(max(k + cx * cx + cy * cy, 0.0)))


def ring_centre(frame: Frame, click: np.ndarray, up: np.ndarray, scale: float = 1.0, rounds: int = 4, plane=None):
    """(centre (3,), radius, n_points) of the ring near `click` (3D, camera frame), or None if too little of it is seen.
    `up` is the unit normal of the surface the ring rests on (use the scene's dominant plane: it is far more stable than a local fit);
    heights are measured along it from the surface the ring rests on, which is found from the points themselves, or is `plane` (the
    support plane under the ring, see tube_rod.support_plane) when given: then the ring's centre is half its top height above it."""
    r_out = (RING_R + RING_r) * scale
    cam = frame.camera
    pts = cam.depth_to_points(frame.depth_m, cam.window_around(click, 2.5 * r_out))
    pts = pts[np.linalg.norm(pts - click, axis=1) < 2.2 * r_out]
    if plane is not None:
        up, base, h = plane.normal, -plane.offset, plane.height(pts)
    else:
        base = float(np.percentile(pts @ up, 5))                          # the lowest nearby surface
        h = pts @ up - base
    keep = (h > 0.003) & (h < 0.012 + 10 * RING_r * scale)                 # a few mm up to several ring heights above the plane: ring yes, tall rod mostly no
    pts, h = pts[keep], h[keep]
    if len(pts) < 60:
        return None
    e1 = perpendicular(up)
    e2 = np.cross(up, e1)
    xy = np.c_[pts @ e1, pts @ e2]
    centre, radius = xy.mean(axis=0), r_out
    for _ in range(rounds):
        d = np.linalg.norm(xy - centre, axis=1)
        rim = xy[(d > 0.7 * radius) & (d < 1.25 * radius)]               # the outer rim and wall; the hole and the rod are inside
        if len(rim) < 40:
            return None
        centre, radius = _circle(rim)
        radius = float(np.clip(radius, 0.8 * r_out, 1.5 * r_out))
    # centre height: the surface the ring rests on is seen through its hole; the ring's top is the upper end of the rim's heights.
    lat = np.linalg.norm(xy - centre, axis=1)
    inside = h[(lat < 0.5 * radius) & (h > 0.002)]
    floor = 0.0 if plane is not None else (float(np.median(inside)) if len(inside) >= 30 else 0.0)   # the rod fills the hole: not a floor
    rim = h[(lat > 0.8 * radius) & (lat < 1.15 * radius) & (h < floor + 6 * RING_r * scale)]
    top = float(np.percentile(rim, 90)) if len(rim) >= 30 else floor + 2 * RING_r * scale
    mid = (floor + max(top, floor + 4e-3)) / 2
    c3 = centre[0] * e1 + centre[1] * e2 + up * (base + mid)
    return c3, radius, len(pts)
