"""Polish a traced centerline: pull it onto the middle of the tube using the depth points around it."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from . import curves
from .estimates import TubeEstimate
from .geometry import Donut
from .scene import Frame, Plane, SceneConfig, fit_plane, tube_candidates
from .tube_depth import centre_on_tube


def polish(tube: TubeEstimate, frame: Frame, donut: Donut, plane: Plane | None = None, iterations: int = 2,
           window: float = 0.02, gain: float = 0.7, sigma: float = 0.003,
           rng: np.random.Generator | None = None, scene_cfg: SceneConfig | None = None) -> TubeEstimate:
    """Re-centre every centerline sample on the tube cross-section found in a small window around it, then re-smooth.
    Fixes the corner cutting that jumps over missing data and spline smoothing cause. Samples with too few nearby
    points (inside depth holes, behind the ring) are left to the smoothing."""
    if not tube.ok:
        return tube
    window, sigma = window * donut.scale, sigma * donut.scale     # the defaults are for the full-size donut
    rng = rng or np.random.default_rng(0)
    plane = plane or fit_plane(frame, rng)
    points = tube_candidates(frame, donut, plane, scene_cfg or SceneConfig())
    tree = cKDTree(points)
    path = tube.centerline
    for _ in range(iterations):
        tangent = curves.tangents(path)
        moved = path.copy()
        for i, (p, t) in enumerate(zip(path, tangent)):
            near = tree.query_ball_point(p, window)
            if len(near) >= 6:
                offset, _ = centre_on_tube(points[near] - p, p, t, tube.radius)
                moved[i] = p + gain * offset
        path = curves.smooth(moved, sigma)
    index = int(np.argmin(np.linalg.norm(path - donut.centre, axis=1)))
    return replace(tube, method=tube.method + "+polish", centerline=path, donut_index=index)
