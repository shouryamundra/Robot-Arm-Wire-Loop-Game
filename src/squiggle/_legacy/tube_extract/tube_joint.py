"""Estimator J: fit ONE smooth tube (cubic B-spline centerline + constant radius) to the depth points and the mask together.

The other methods chain local decisions and then smooth. Here the whole tube is a single model with few parameters, so
what we know about tubes does the work: it is smooth, it has one radius, depth points lie on its surface, and its
outline lies inside the mask. Gaps in the data (the ring hides the tube, depth holes) are bridged by smoothness.

Algorithm (foot-point iteration, each step is one small linear least-squares solve):
  1. Start from an initial centerline (from another method) and fit the spline to it.
  2. Repeat: for every depth point find the closest spline parameter; the point implies a tube-axis position one radius
     further along the line from the point to the curve. For every mask node (the middle of the tube seen in the image)
     find the closest spline parameter; the spline there must lie on the camera ray through that pixel (this constrains
     the position across the line of sight and leaves depth to the depth points).
     Solve for the control points with these constraints, robust weights, and a smoothness penalty.
  3. The radius is the median distance of the depth points from the curve.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

from . import curves
from .estimates import TubeEstimate
from .geometry import Camera, Donut
from .scene import Frame, Plane, SceneConfig, fit_plane, tube_candidates
from .scaling import scaled
from .tube_silhouette import SilhouetteConfig, trace_halves

DEGREE = 3


@dataclass
class JointConfig:
    control_spacing: float = 0.05    # one spline control point per this much tube length (m)
    iterations: int = 8
    smooth_sigma: float = 0.02       # a 2 cm second difference between control points costs as much as one data sigma (m)
    gate: float = 0.03               # depth points further than this from the tube surface are ignored (m)
    depth_noise_k: float = 0.0034    # D435 depth noise is about k * z^2 metres
    node_px: float = 1.0             # lateral accuracy of mask nodes (pixels)
    node_gate_px: float = 12.0       # mask nodes further than this from the projected spline are ignored (pixels)
    radius_limits: tuple = (0.004, 0.02)


def _basis(u: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """(len(u), n_control) B-spline basis matrix."""
    return BSpline.design_matrix(np.clip(u, 0.0, 1.0 - 1e-12), knots, DEGREE).toarray()


def _knots(n_control: int) -> np.ndarray:
    return np.r_[[0.0] * (DEGREE + 1), np.linspace(0, 1, n_control - DEGREE + 1)[1:-1], [1.0] * (DEGREE + 1)]


def fit_spline(points: np.ndarray, init: np.ndarray, radius: float, camera: Camera | None = None,
               nodes_uv: np.ndarray | None = None, cfg: JointConfig | None = None):
    """Fit the tube model. points = (N,3) depth points near the tube; init = (M,3) starting centerline (ordered);
    nodes_uv = (J,2) pixel positions of the tube's middle from the mask (needs `camera`).
    Returns (centerline (K,3) dense, radius, info dict)."""
    cfg = cfg or JointConfig()
    length = curves.arc_length(init)[-1]
    n_control = max(6, int(curves.arc_length(init[::5])[-1] / cfg.control_spacing) + DEGREE)   # coarse length: jitter must not add controls
    knots = _knots(n_control)
    # initial control points: least-squares fit of the spline to the starting centerline (chord-length parameters)
    u0 = curves.arc_length(init) / length
    control = np.linalg.lstsq(_basis(u0, knots), init, rcond=None)[0]
    d2 = np.diff(np.eye(n_control), 2, axis=0)                              # second-difference operator
    smooth = np.kron(d2.T @ d2, np.eye(3)) / cfg.smooth_sigma ** 2
    grid = np.linspace(0, 1, max(int(length / 0.004), 50))
    grid_basis = _basis(grid, knots)
    used_points = used_nodes = 0

    for _ in range(cfg.iterations):
        dense = grid_basis @ control
        tree = cKDTree(dense)
        A = smooth.copy()
        rhs = np.zeros(3 * n_control)

        # depth points: each implies an axis position one radius from it, towards the curve
        dist, idx = tree.query(points)
        keep = np.abs(dist - radius) < cfg.gate
        if keep.any():
            q, foot, d = points[keep], dense[idx[keep]], dist[keep]
            towards = (foot - q) / np.maximum(d, 1e-6)[:, None]
            target = q + radius * towards
            sigma = np.maximum(0.003, cfg.depth_noise_k * q[:, 2] ** 2)
            w = 1.0 / (sigma ** 2 * (1.0 + ((d - radius) / (2 * sigma)) ** 2))   # Cauchy-style robust weight
            B = grid_basis[idx[keep]]
            A += np.kron(B.T @ (B * w[:, None]), np.eye(3))
            rhs += (B.T @ (target * w[:, None])).reshape(-1)
            used_points = int(keep.sum())
            radius = float(np.clip(np.median(d), *cfg.radius_limits))

        # mask nodes: the spline must pass through the camera ray of each node
        if nodes_uv is not None and camera is not None and len(nodes_uv):
            uv_dense = camera.project(dense)
            dist2d, idx2 = cKDTree(uv_dense).query(nodes_uv)
            ok = dist2d < cfg.node_gate_px
            if ok.any():
                ray = np.stack([(nodes_uv[ok, 0] - camera.cx) / camera.fx, (nodes_uv[ok, 1] - camera.cy) / camera.fy,
                                np.ones(ok.sum())], axis=1)
                ray /= np.linalg.norm(ray, axis=1, keepdims=True)
                z = dense[idx2[ok], 2]
                w = 1.0 / (cfg.node_px * z / camera.fx) ** 2
                perp = np.eye(3)[None] - ray[:, :, None] * ray[:, None, :]       # removes the along-the-ray component
                B = grid_basis[idx2[ok]]
                A += np.einsum("ik,il,iab->kalb", B, B * w[:, None], perp).reshape(3 * n_control, 3 * n_control)
                used_nodes = int(ok.sum())

        control = np.linalg.solve(A + 1e-9 * np.eye(len(A)), rhs).reshape(n_control, 3)

    centerline = curves.resample(grid_basis @ control, 0.004)
    return centerline, radius, dict(control_points=n_control, depth_points_used=used_points, mask_nodes_used=used_nodes)


def fit_joint(frame: Frame, donut: Donut, init: TubeEstimate, mask: np.ndarray | None = None,
              cfg: JointConfig | None = None, plane: Plane | None = None,
              rng: np.random.Generator | None = None, scene_cfg: SceneConfig | None = None) -> TubeEstimate:
    """Refine `init` (any estimator's result, ordered base -> tip) by fitting one smooth tube to depth and, if given, the mask."""
    cfg = cfg or scaled(JointConfig(), donut.scale, "control_spacing", "smooth_sigma", "gate", "radius_limits")
    if not init.ok or len(init.centerline) < 10:
        return init
    t0 = time.perf_counter()
    plane = plane or fit_plane(frame, rng or np.random.default_rng(0))
    points = tube_candidates(frame, donut, plane, scene_cfg or SceneConfig())
    nodes = None
    if mask is not None:
        halves = trace_halves(frame.camera, donut, mask, scaled(SilhouetteConfig(), donut.scale, "start_offset", "step", "radius_limits"))
        chain = np.vstack([halves[0][::-1], halves[1]])
        nodes = chain[chain[:, 3] > 0][:, :2]
    centerline, radius, info = fit_spline(points, init.centerline, init.radius, frame.camera, nodes, cfg)
    index = int(np.argmin(np.linalg.norm(centerline - donut.centre, axis=1)))
    timings = dict(init.timings_ms, joint=(time.perf_counter() - t0) * 1e3)
    return replace(init, method=init.method + "+joint", centerline=centerline, donut_index=index, radius=radius,
                   quality={**init.quality, **info}, timings_ms=timings)
