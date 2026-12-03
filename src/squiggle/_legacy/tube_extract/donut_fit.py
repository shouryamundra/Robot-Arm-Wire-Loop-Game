"""Donut pose from depth when only a rough position is known (e.g. from a 2D detector plus depth).

Fits the known torus (R = 37.5 mm, r = 12.5 mm) to the depth points near the guess. Points on the table are dropped
first. A coarse search tries many axis directions and a few centre shifts at once; the best few are refined by robust
least squares. A torus is symmetric, so the axis sign is irrelevant.

Score of a candidate pose (lower is better): minus the number of points lying on the donut surface (a smooth count,
so tube and clutter points far from the surface simply do not contribute) plus a penalty for points *inside* the
donut, which is impossible for a surface measurement.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .geometry import RING_R, RING_r, Donut, perpendicular, unit
from .scene import Frame, Plane, fit_plane

SIGMA = 0.004         # a point this far from the surface counts as ~0.37 of a supporting point (m)
SIGMA_COARSE = 0.010  # wider kernel for the coarse search, so a centre error of a few mm still scores well
INSIDE = 0.006        # a point deeper than this inside the solid is penalised (m)
INSIDE_WEIGHT = 1.0


def _hemisphere(n: int) -> np.ndarray:
    """n roughly evenly spread unit vectors on the upper hemisphere (Fibonacci spiral)."""
    i = np.arange(n) + 0.5
    z = i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def _scores(points: np.ndarray, centre: np.ndarray, axes: np.ndarray, sigma: float = SIGMA, scale: float = 1.0) -> np.ndarray:
    """Score of the donut at `centre` for each of the candidate unit `axes` (A,3) -> (A,)."""
    v = points - centre
    along = v @ axes.T                                              # (M, A)
    radial = np.sqrt(np.maximum((v * v).sum(axis=1)[:, None] - along ** 2, 0.0))
    d = np.sqrt((radial - RING_R * scale) ** 2 + along ** 2) - RING_r * scale
    return -np.exp(-(d / sigma) ** 2).sum(axis=0) + INSIDE_WEIGHT * (d < -INSIDE).sum(axis=0)


def _distinct(candidates, count: int, min_dist: float = 0.024, min_angle_deg: float = 25.0):
    """The best `count` candidates (score, centre, axis, in score order) that differ from each other in position or axis,
    so the refinement budget is not spent on near-duplicates of one pose."""
    chosen = []
    cos_min = np.cos(np.deg2rad(min_angle_deg))
    for cand in candidates:
        if all(np.linalg.norm(cand[1] - c[1]) >= min_dist or abs(cand[2] @ c[2]) <= cos_min for c in chosen):
            chosen.append(cand)
            if len(chosen) == count:
                break
    return chosen


def fit_donut(frame: Frame, guess_centre, search_radius: float = 0.09, n_axes: int = 150, n_refine: int = 12,
              plane: Plane | None = None, rng: np.random.Generator | None = None, scale: float = 1.0):
    """Returns (Donut, support) or None if there are too few points. `support` = number of depth points within 5 mm
    of the fitted donut surface (a few dozen or more means a trustworthy fit). `scale` is the donut's size relative to the
    full-size one (0.5 for the half-size test objects); search distances scale with it, the sensor-noise kernel does not."""
    guess = np.asarray(guess_centre, float)
    search_radius *= scale
    cam = frame.camera
    plane = plane or fit_plane(frame, rng or np.random.default_rng(0))
    pts = cam.depth_to_points(frame.depth_m, cam.window_around(guess, search_radius))
    pts = pts[(np.linalg.norm(pts - guess, axis=1) < search_radius) & (plane.height(pts) > 0.008 * scale)]
    if len(pts) < 40:
        return None

    axes = _hemisphere(n_axes)
    grid = np.linspace(-0.024, 0.024, 7) * scale                     # +-24 mm around the guess (full size), 8 mm apart
    shifts = np.array([[x, y, z] for x in grid for y in grid for z in grid])
    candidates = []                                                  # (score, centre, axis)
    for shift in shifts:
        s = _scores(pts, guess + shift, axes, SIGMA_COARSE * max(scale, 0.7), scale)
        for k in np.argsort(s)[:6]:
            candidates.append((s[k], guess + shift, axes[k]))
    candidates.sort(key=lambda c: c[0])

    best = None
    for _, centre0, a0 in _distinct(candidates, n_refine, 0.024 * scale):
        e1 = perpendicular(a0)
        e2 = np.cross(a0, e1)

        def residual(x):
            return Donut(x[:3], unit(a0 + x[3] * e1 + x[4] * e2), scale).torus_distance(pts)

        sol = least_squares(residual, np.r_[centre0, 0.0, 0.0], loss="arctan", f_scale=0.006)   # bounded: clutter stops pulling
        donut = Donut(sol.x[:3], unit(a0 + sol.x[3] * e1 + sol.x[4] * e2), scale)
        score = _scores(pts, donut.centre, donut.axis[None], scale=scale)[0]
        if best is None or score < best[1]:
            best = (donut, float(score))
    donut = best[0]
    return donut, int((np.abs(donut.torus_distance(pts)) < 0.005).sum())
