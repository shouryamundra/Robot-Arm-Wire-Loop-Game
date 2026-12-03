"""Method A: follow the tube outward from the donut using only depth.

Idea: the tube is a thin smooth curve and we know where it starts (through the donut hole). From there take small
steps. At each step look at the depth points in a small window ahead, move to the middle of the tube cross-section,
turn a little towards where the tube actually went, and repeat. Depth holes are crossed by coasting straight on
for a few steps. The end of the tube is where the points run out; the base is where we reach the table plane.

No segmentation and no learning: everything that is not near the traced curve is ignored.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from . import curves
from .estimates import TubeEstimate
from .geometry import Donut, unit
from .scaling import scaled
from .scene import Frame, Plane, SceneConfig, fit_plane, order_base_to_tip, tube_candidates, tube_start_points


@dataclass
class TraceConfig:
    start_offset: float = 0.03     # start this far beyond the donut centre along its axis (clear of the ring) (m)
    step: float = 0.008            # distance between trace nodes (m)
    window: float = 0.022          # radius of the point neighbourhood used at each step (m)
    min_points: int = 6            # fewer points than this in the window counts as a gap
    max_gap_steps: int = 6         # coast over at most this many gap steps (6 * 8 mm = 48 mm), then call it the end
    max_steps: int = 140           # safety limit (about 1.1 m of tube per direction)
    radius_guess: float = 0.009    # initial tube radius (m); refined while tracing
    base_height: float = 0.012     # reaching this height above the plane means we are at the base (m)
    smooth_sigma: float = 0.003    # expected noise of the traced nodes for the final spline (m)
    slab: float = 0.012            # keep points within this distance along the tube from the node when centering (m)
    start_radius: float = 0.035    # neighbourhood used to find the tube direction at the start (m)
    radius_limits: tuple = (0.003, 0.016)   # accepted range of the per-step radius estimate (m)
    radius_clip: tuple = (0.004, 0.015)     # range of the final radius (m)
    # every length above is for the full-size donut; trace_tube_depth multiplies them by donut.scale


def _scaled_config(scale: float) -> TraceConfig:
    """Default settings for a donut of the given size (lengths scale, counts only as much as the point density allows)."""
    cfg = scaled(TraceConfig(), scale, "start_offset", "step", "window", "radius_guess", "base_height", "smooth_sigma", "slab",
                 "start_radius", "radius_limits", "radius_clip")
    return replace(cfg, min_points=max(3, round(cfg.min_points * scale))) if scale != 1.0 else cfg


def _start_direction(points, tree, start, along, radius):
    """Tube direction near the start: principal axis of the points around it, signed to agree with `along`."""
    near = tree.query_ball_point(start, radius)
    if len(near) < 10:
        return along
    p = points[near]
    axis = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)[2][0]
    return axis if axis @ along >= 0 else -axis


def centre_on_tube(rel, pred, tangent, radius):
    """Offset from `pred` to the tube axis, given neighbouring points `rel` (relative to pred), plus a half-width
    estimate (or None if too few points).

    The camera sees the near half of the tube. Sideways, the middle of the visible band is the axis. Along the viewing
    ray the visible surface is one radius in front of the axis, so move one radius away from the camera."""
    ray = unit(pred)
    side = np.cross(tangent, ray)
    if np.linalg.norm(side) < 0.15:                       # looking straight down the tube: use the centroid
        return (rel - np.outer(rel @ tangent, tangent)).mean(axis=0), None
    side = unit(side)
    behind = unit(ray - (ray @ tangent) * tangent)
    across, depth = rel @ side, rel @ behind
    lo, hi = np.percentile(across, [10, 90])
    half_width = (hi - lo) / 2 * 1.25 if len(rel) >= 12 else None   # 10-90 percentile band covers ~80 % of the width
    # the median depth of the visible half is 0.866 radius in front of the axis (and, unlike a low percentile, is not
    # pulled towards the camera by depth noise)
    return side * (lo + hi) / 2 + behind * (np.median(depth) + 0.866 * radius), half_width


def _follow(points, tree, start, direction, plane: Plane, cfg: TraceConfig):
    """Trace one way. Returns (nodes (K,3), reached_base, radius, stats)."""
    pos, tangent, radius = start.copy(), unit(direction), cfg.radius_guess
    nodes, gaps, reached, data_steps = [pos.copy()], 0, False, 0
    for _ in range(cfg.max_steps):
        pred = pos + tangent * cfg.step
        near = tree.query_ball_point(pred, cfg.window)
        if len(near) < cfg.min_points:                    # depth hole or end of the tube: coast straight on
            gaps += 1
            if gaps > cfg.max_gap_steps:
                del nodes[len(nodes) - cfg.max_gap_steps:]    # drop the coasted tail beyond the real end
                break
            pos = pred
        else:
            gaps = 0
            data_steps += 1
            rel = points[near] - pred
            in_slab = np.abs(rel @ tangent) < cfg.slab    # keep a thin slice across the tube
            if in_slab.sum() >= 5:
                rel = rel[in_slab]
            offset, half_width = centre_on_tube(rel, pred, tangent, radius)
            if half_width is not None and cfg.radius_limits[0] < half_width < cfg.radius_limits[1]:
                radius = 0.8 * radius + 0.2 * half_width
            new = pred + offset
            move = new - pos
            if np.linalg.norm(move) < 1e-6:
                break
            tangent = unit(0.5 * tangent + 0.5 * unit(move))   # turn gradually
            pos = new
        nodes.append(pos.copy())
        if plane.height(pos[None])[0] < cfg.base_height:
            reached = True
            break
    return np.array(nodes), reached, radius, dict(steps=len(nodes) - 1, data_steps=data_steps)


def trace_tube_depth(frame: Frame, donut: Donut, cfg: TraceConfig | None = None, scene_cfg: SceneConfig | None = None,
                     plane: Plane | None = None, rng: np.random.Generator | None = None) -> TubeEstimate:
    """Estimate the tube centerline through `donut` from depth alone."""
    cfg = cfg or _scaled_config(donut.scale)
    scene_cfg = scene_cfg or SceneConfig()
    rng = rng or np.random.default_rng(0)
    timings = {}

    t = time.perf_counter()
    plane = plane or fit_plane(frame, rng)
    timings["plane"] = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    points = tube_candidates(frame, donut, plane, scene_cfg)
    timings["crop"] = (time.perf_counter() - t) * 1e3
    if len(points) < 50:
        return TubeEstimate("A-depth", donut.centre[None], 0, cfg.radius_guess, False,
                            {"failed": "fewer than 50 candidate points"}, timings)

    t = time.perf_counter()
    tree = cKDTree(points)
    halves = []
    for start, along in tube_start_points(donut, cfg.start_offset):
        halves.append(_follow(points, tree, start, _start_direction(points, tree, start, along, cfg.start_radius), plane, cfg))
    (path_a, reached_a, r_a, st_a), (path_b, reached_b, r_b, st_b) = halves
    base_half, tip_half = order_base_to_tip(path_a, path_b, plane)
    # join the two halves directly: the donut sits off the tube axis, so its centre must not be a waypoint
    centerline = curves.smooth(np.vstack([base_half[::-1], tip_half]), cfg.smooth_sigma)
    donut_index = int(np.argmin(np.linalg.norm(centerline - donut.centre, axis=1)))
    timings["trace"] = (time.perf_counter() - t) * 1e3

    steps = st_a["steps"] + st_b["steps"]
    quality = dict(candidate_points=len(points), data_fraction=(st_a["data_steps"] + st_b["data_steps"]) / max(steps, 1),
                   tip_nodes=len(tip_half), base_nodes=len(base_half))
    return TubeEstimate("A-depth", centerline, donut_index, float(np.clip(np.median([r_a, r_b]), *cfg.radius_clip)),
                        bool(reached_a or reached_b), quality, timings)
