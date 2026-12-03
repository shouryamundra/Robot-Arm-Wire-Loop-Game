"""Slide path for the donut along a traced tube, with a clearance check.

The donut centre follows the centerline, its axis follows the tangent. The donut starts where it actually is (offset
and tilted inside the tube's slack) and that offset is relaxed towards zero whenever there is room. Where the ring
would touch the tube (e.g. a tight bend, or another part of the tube inside its 50 mm reach) a small random search
over offset and tilt looks for a clear pose. Clearance is computed against the whole traced centerline, not just the
stretch ahead. If no clear pose exists at some waypoint the plan stops there and is reported infeasible.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import curves
from .estimates import SlidePlan, TubeEstimate
from .geometry import RING_R, RING_r, Donut, ring_spines, unit
from .scaling import scaled


@dataclass
class PlanConfig:
    margin: float = 0.003        # clearance we want (m); below 0 the ring touches the tube
    overshoot: float = 0.075     # keep going this far past the free end so the ring is fully off (m)
    search_tries: int = 60       # random poses tried (in one batch) at a waypoint that is too tight
    spine_points: int = 72       # points used to represent the donut's spine
    relax: float = 0.7           # each waypoint tries to shrink the offset/tilt by this factor


def _clearances(obstacle: cKDTree, tube_radius: float, centres, axes, n_spine, R: float = RING_R, r: float = RING_r) -> np.ndarray:
    """Gap between the donut surface and the tube surface for each of B donut poses (negative = touching)."""
    spines = ring_spines(centres, axes, n_spine, R)
    dist = obstacle.query(spines.reshape(-1, 3))[0].reshape(len(centres), n_spine)
    return dist.min(axis=1) - (tube_radius + r)


def plan_slide(tube: TubeEstimate, donut: Donut, cfg: PlanConfig | None = None,
               rng: np.random.Generator | None = None) -> SlidePlan:
    cfg = cfg or scaled(PlanConfig(), donut.scale, "margin", "overshoot")      # the defaults are for the full-size donut
    rng = rng or np.random.default_rng(0)
    t0 = time.perf_counter()
    if not tube.ok:
        return SlidePlan(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), False, "no tube found past the donut", 0.0)

    forward = tube.forward
    path = np.vstack([forward, curves.extend_straight(forward, cfg.overshoot)])
    tang = curves.tangents(path)
    u, v = curves.transport_frames(tang)
    obstacle = cKDTree(np.vstack([tube.centerline, path[len(forward):]]))   # the tube plus its straight extension

    def poses(i, offsets, tilts):
        """Donut poses at path point i for B (offset, tilt) pairs, each a 2-vector in the (u, v) frame."""
        centres = path[i] + offsets[:, :1] * u[i] + offsets[:, 1:] * v[i]
        axes = tang[i] + tilts[:, :1] * u[i] + tilts[:, 1:] * v[i]
        return centres, axes / np.linalg.norm(axes, axis=1, keepdims=True)

    def clear(i, offsets, tilts):
        centres, axes = poses(i, offsets, tilts)
        return _clearances(obstacle, tube.radius, centres, axes, cfg.spine_points, donut.R, donut.r)

    # start from the donut's real offset and tilt relative to the path
    d0 = donut.centre - path[0]
    a0 = donut.axis if donut.axis @ tang[0] >= 0 else -donut.axis
    offset, tilt = np.array([d0 @ u[0], d0 @ v[0]]), np.array([a0 @ u[0], a0 @ v[0]])
    if not tube.quality.get("trust_donut_axis", True):      # the donut pose is only roughly known (see tube_rod): the ring is threaded on
        offset, tilt = np.zeros(2), np.zeros(2)             # the tube, so start centred and aligned and keep the margin from there

    centres, axes, clearance = [], [], []
    for i in range(len(path)):
        keep, relaxed = clear(i, np.array([offset, offset * cfg.relax]), np.array([tilt, tilt * cfg.relax]))
        if relaxed >= cfg.margin:
            offset, tilt, best = offset * cfg.relax, tilt * cfg.relax, relaxed
        elif keep >= cfg.margin:
            best = keep
        else:                                           # too tight: try many nearby poses at once
            o = np.clip(offset + rng.normal(0, 0.003 * donut.scale, (cfg.search_tries, 2)), -0.02 * donut.scale, 0.02 * donut.scale)
            t = np.clip(tilt + rng.normal(0, 0.08, (cfg.search_tries, 2)), -0.6, 0.6)
            c = clear(i, o, t)
            k = int(c.argmax())
            best = keep
            if c[k] > keep:
                best, offset, tilt = c[k], o[k], t[k]
        centre, axis = (a[0] for a in poses(i, offset[None], tilt[None]))
        centres.append(centre)
        axes.append(axis)
        clearance.append(best)
        if best < 0:                                    # no clear pose here: stop, the path is blocked
            break

    clearance = np.array(clearance)
    feasible = bool(clearance.min() >= 0)
    reason = "" if feasible else f"donut touches the tube at waypoint {len(clearance) - 1} of {len(path)}"
    return SlidePlan(np.array(centres), np.array(axes), clearance, feasible, reason, (time.perf_counter() - t0) * 1e3)


def true_clearance(plan: SlidePlan, true_centerline: np.ndarray, true_radius: float, spine_points: int = 72, R: float = RING_R, r: float = RING_r) -> float:
    """Clearance of a plan against the real tube (used when ground truth is known, e.g. synthetic scenes)."""
    if len(plan.centres) == 0:
        return -1.0
    return float(_clearances(cKDTree(true_centerline), true_radius, plan.centres, plan.axes, spine_points, R, r).min())
