"""GROUND TRUTH FROM THE ROD STL: FOR SCORING ONLY. The competition provides no STL, so nothing in the perception/planning code may import this module.
The STL is the half-scale base + zig-zag rod (resources/stl/00_half_scale_original_base_rod.stl). It only describes ONE shape, so it is a valid truth only for a
recording of that same rod; `stl_visible_fraction` / `inlier_median_mm` say how well the STL matches the observed rod surface (a bad fit = a different rod, or a bad registration).
Registration (the camera only sees the front surface, so observed points may not lie behind the axis: without that term the fit can sit one rod-diameter in front of the true axis): the rod stands on the base plane (so the STL's up = plane up), the unknowns are yaw about up and a shift in the plane, found by making the observed rod surface
points lie at the rod radius from the STL centreline (coarse-to-fine grid). Mirror is covered by yaw (the STL rod is flat)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .._legacy.tube_extract import rod_model
from ..types import DonutPose, Observation


def stl_centreline_m() -> np.ndarray:
    """(N,3): x, y(0), height above the plate TOP in metres, STL frame; ordered base -> tip."""
    c = rod_model.load_centreline() / 1000.0
    c = c.copy(); c[:, 2] -= rod_model.PLATE_TOP / 1000.0
    return c


def _place(c: np.ndarray, yaw: float, shift: np.ndarray, root_xy: np.ndarray, frame) -> np.ndarray:
    """STL centreline -> camera frame: root at root_xy + shift in plane coordinates, rotated by yaw about up."""
    x = c[:, 0] - c[0, 0]; ca, sa = np.cos(yaw), np.sin(yaw)
    q = np.stack([root_xy[0] + shift[0] + ca * x, root_xy[1] + shift[1] + sa * x, c[:, 2]], 1)
    return frame.to_camera(q)


def register(obs: Observation, donut: DonutPose, radius: float = rod_model.ROD_RADIUS / 1000.0):
    """Returns (truth centreline in the camera frame (above the donut top), quality dict). Trust the truth only if stl_visible_fraction is high (~1) and inlier_median_mm is ~1-2 mm."""
    c = stl_centreline_m(); fr = donut.frame; Q = fr.coords(obs.points()); ok = obs.valid
    lat = np.hypot(Q[..., 0] - donut.xy[0], Q[..., 1] - donut.xy[1])
    sel = ok & ~donut.body & (Q[..., 2] > donut.top + 0.01) & (Q[..., 2] < c[:, 2].max() + 0.02) & (lat < 0.35)
    obs_pts = obs.points()[sel][::5]
    if len(obs_pts) < 200: raise RuntimeError("too few rod points to register the STL")

    def cost(yaw, sh):
        """minus the number of observed points on the camera-facing surface of the STL tube (count-based: robust to clutter)."""
        ax = _place(c, yaw, sh, donut.xy, fr); d, i = cKDTree(ax).query(obs_pts)
        ray = ax[i] / np.linalg.norm(ax[i], axis=1, keepdims=True); behind = ((obs_pts - ax[i]) * ray).sum(1)      # > 0: the point is farther than the axis
        return -float(np.exp(-((d - radius) / 0.004) ** 2)[behind < 0.002].sum())
    best = (1e9, 0, np.zeros(2))
    for yaw in np.deg2rad(np.arange(0, 360, 3)):
        for dx in (-0.012, -0.006, 0, 0.006, 0.012):
            for dy in (-0.012, -0.006, 0, 0.006, 0.012):
                k = cost(yaw, np.array([dx, dy]))
                if k < best[0]: best = (k, yaw, np.array([dx, dy]))
    k, yaw, sh = best; step_y, step_s = np.deg2rad(1.5), 0.003
    for _ in range(5):                                                                       # local search around the best pose, step halves each round
        cand = None
        for dyaw in (-step_y, 0, step_y):
            for dx in (-step_s, 0, step_s):
                for dy in (-step_s, 0, step_s):
                    kk = cost(yaw + dyaw, sh + np.array([dx, dy]))
                    if kk < k - 1e-9: k, cand = kk, (yaw + dyaw, sh + np.array([dx, dy]))
        if cand is not None: yaw, sh = cand
        step_y, step_s = step_y / 2, step_s / 2
    truth = _place(c, yaw, sh, donut.xy, fr)
    h = fr.coords(truth)[:, 2]
    d = cKDTree(truth).query(obs_pts)[0]; near = d < 0.02                                    # observed points that belong to this rod (the rest is clutter)
    t_obs = cKDTree(obs_pts); visible = float((t_obs.query(truth)[0] < 0.012).mean())      # share of the STL centreline with observed rod surface within 12 mm
    quality = dict(inlier_median_mm=float(np.median(np.abs(d[near] - radius)) * 1000) if near.any() else float("nan"), stl_visible_fraction=visible, yaw_deg=float(np.rad2deg(yaw) % 360), shift_mm=(sh * 1000).tolist())
    return truth[h > donut.top + 0.006], quality
