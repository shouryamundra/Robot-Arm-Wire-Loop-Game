"""Method B: follow the tube's silhouette in the image, then lift it to 3D with whatever depth exists.

Why: shiny or thin tubes often have no depth, but their outline in the colour image is still clear. So the 2D
centerline is traced on a binary tube mask (from SAM 3 or any segmenter), and depth only supplies the missing
third coordinate.

Steps
1. Trace the mask outward from the donut in both directions. At every step scan across the tube, move to the middle of
   the band and record its width in pixels.
2. Tube radius: from nodes that have depth, r = w z / (2 f) (corrected for the near-surface offset). If there is no
   depth, use the donut as a ruler: near the donut the tube is at the donut's depth, so r = w z_donut / (2 f).
3. Depth of each node: measured depth + r where available; otherwise the width cue z = 2 r f / w (a tube of constant
   radius looks narrower the further away it is; accurate to about 1 px of width, so weak, hence low weight).
4. Fit smoothing splines to u(s), v(s) (accurate, from the mask) and z(s) (noisy, weighted by its noise), back-project.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import UnivariateSpline

from . import curves
from .estimates import TubeEstimate
from .geometry import Donut, unit
from .scaling import scaled
from .scene import Frame, Plane, fit_plane, tube_start_points


@dataclass
class SilhouetteConfig:
    start_offset: float = 0.03       # start this far beyond the donut centre along its axis (m)
    step: float = 0.008              # distance between trace nodes (m); converted to pixels at the donut's depth
    max_steps: int = 140
    max_gap_steps: int = 6           # coast over at most this many steps where the mask is missing
    width_jump: float = 1.8          # a band this many times wider than usual = two tube parts merged: do not trust it
    depth_noise_k: float = 0.0034    # D435 depth noise is about k * z^2 metres
    radius_limits: tuple = (0.004, 0.02)


def _runs(line: np.ndarray):
    """(start, end) index pairs of consecutive True runs in a boolean array (end exclusive)."""
    d = np.diff(np.r_[False, line, False].astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _cross_section(mask, centre, normal, half_len, snap):
    """Scan the mask along a line through `centre` in direction `normal`. Returns (offset of the band's middle, band
    width) in pixels for the run nearest the centre, or None if there is none within `snap` pixels."""
    offsets = np.arange(-half_len, half_len + 1)
    uv = centre[None, :] + offsets[:, None] * normal[None, :]
    u, v = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
    h, w = mask.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    line = np.zeros(len(offsets), bool)
    line[inside] = mask[v[inside], u[inside]]
    runs = _runs(line)
    if not runs:
        return None
    c = half_len

    def gap(run):          # distance from the scan centre to the run (0 if the centre is inside it)
        return 0 if run[0] <= c < run[1] else min(abs(run[0] - c), abs(run[1] - 1 - c))

    best = min(runs, key=gap)
    if gap(best) > snap:
        return None
    return offsets[best[0]:best[1]].mean(), best[1] - best[0]


def _trace_mask(mask, start_uv, direction_uv, step_px, scale, cfg: SilhouetteConfig):
    """March along the mask. scale = pixels per metre at the donut. Returns (K,4) rows (u, v, width_px, seen)."""
    half_len = int(0.025 * scale) + 4
    pos, tangent = np.asarray(start_uv, float).copy(), unit(direction_uv)
    nodes, gaps, width_ref = [], 0, None
    for i in range(cfg.max_steps):
        pred = pos + tangent * step_px
        normal = np.array([-tangent[1], tangent[0]])
        snap = int(0.03 * scale) + 2 if i == 0 else int(0.012 * scale) + 2   # the first step may be off by the donut's slack
        section = _cross_section(mask, pred, normal, half_len, snap)
        if section is not None and width_ref is not None and section[1] > cfg.width_jump * width_ref:
            section = None                                   # crossing or merged tube parts: coast instead
        if section is not None:
            gaps = 0
            new = pred + normal * section[0]
            width_ref = section[1] if width_ref is None else 0.8 * width_ref + 0.2 * section[1]
            tangent = unit(0.5 * tangent + 0.5 * unit(new - pos))
            pos = new
            nodes.append((pos[0], pos[1], section[1], True))
        else:
            gaps += 1
            if gaps > cfg.max_gap_steps:
                del nodes[len(nodes) - cfg.max_gap_steps:]       # drop the coasted tail beyond the real end
                break
            pos = pred
            nodes.append((pos[0], pos[1], np.nan, False))
        if not (0 <= pos[0] < mask.shape[1] and 0 <= pos[1] < mask.shape[0]):
            break
    return np.array(nodes).reshape(-1, 4)


def _surface_depth(depth, mask, u, v, width):
    """Median measured depth on the middle of the tube band at (u, v), or nan if there is none."""
    r = max(1.5, 0.25 * width / 2)
    k = int(np.ceil(r))
    u0, v0 = int(round(u)), int(round(v))
    sub_d = depth[max(v0 - k, 0):v0 + k + 1, max(u0 - k, 0):u0 + k + 1]
    sub_m = mask[max(v0 - k, 0):v0 + k + 1, max(u0 - k, 0):u0 + k + 1]
    vals = sub_d[sub_m & (sub_d > 0)]
    return float(np.median(vals)) if len(vals) >= 3 else np.nan


def _estimate_radius(width, z_surface, near_widths, donut_z, f, limits):
    """Tube radius in metres and where it came from."""
    have = np.isfinite(z_surface)
    if have.sum() >= 5:
        k = width[have] / (2 * f)
        r = np.median(k * z_surface[have] / (1 - k))          # w = 2 r f / (z_surface + r)
        source = "depth"
    else:
        r = np.median(near_widths) * donut_z / (2 * f)         # donut as a ruler: same depth near the donut
        source = "donut ruler"
    return float(np.clip(r, *limits)), source


def _fit(x, y, weights):
    """Smoothing spline of y(x) with per-point weights 1/sigma; falls back to a constant for very few points."""
    if len(x) < 4:
        return lambda q: np.full_like(q, np.average(y, weights=weights) if len(y) else 0.0, dtype=float)
    return UnivariateSpline(x, y, w=weights, k=3, s=len(x))


def trace_halves(camera, donut: Donut, mask: np.ndarray, cfg: SilhouetteConfig):
    """Trace the mask outward from the donut, once each way. Returns two (K,4) arrays with rows (u, v, width_px, seen)."""
    scale = camera.fx / donut.centre[2]                        # pixels per metre at the donut's depth
    halves = []
    for start, along in tube_start_points(donut, cfg.start_offset):
        uv0 = camera.project(start)[0]
        direction = camera.project(start + 0.02 * along)[0] - uv0
        if np.linalg.norm(direction) < 1.0:                    # donut axis points at the camera: no usable 2D direction
            halves.append(np.zeros((0, 4)))
            continue
        halves.append(_trace_mask(mask, uv0, direction, max(cfg.step * scale, 2.0), scale * donut.scale, cfg))
    return halves


def trace_tube_silhouette(frame: Frame, donut: Donut, mask: np.ndarray, cfg: SilhouetteConfig | None = None,
                          plane: Plane | None = None, rng: np.random.Generator | None = None) -> TubeEstimate:
    """Estimate the tube centerline through `donut` from a binary tube mask (H,W bool) plus the depth image."""
    cfg = cfg or scaled(SilhouetteConfig(), donut.scale, "start_offset", "step", "radius_limits")
    rng = rng or np.random.default_rng(0)
    cam, timings = frame.camera, {}
    t0 = time.perf_counter()
    plane = plane or fit_plane(frame, rng)
    timings["plane"] = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    halves = trace_halves(cam, donut, mask, cfg)
    if sum(len(h) for h in halves) < 4:
        return TubeEstimate("B-silhouette", donut.centre[None], 0, 0.009, False, {"failed": "no tube found in the mask"}, timings)

    # one chain through the donut: first half reversed, then the second half. The donut centre is not a node: the
    # donut sits off the tube axis, and the spline bridges the gap the ring hides.
    chain = np.vstack([halves[0][::-1], halves[1]])
    u, v, width, seen = chain[:, 0], chain[:, 1], chain[:, 2], chain[:, 3].astype(bool)

    z_surface = np.full(len(chain), np.nan)
    for i in np.flatnonzero(seen):
        z_surface[i] = _surface_depth(frame.depth_m, mask, u[i], v[i], width[i])
    near = np.r_[halves[0][:5, 2], halves[1][:5, 2]]
    near = near[np.isfinite(near)]
    radius, source = _estimate_radius(width[seen], z_surface[seen], near if len(near) else np.array([10.0]),
                                      donut.centre[2], cam.fx, cfg.radius_limits)

    # depth of the tube axis at every node and how much to trust it
    z = np.full(len(chain), np.nan)
    sigma = np.full(len(chain), np.nan)
    has_depth = np.isfinite(z_surface)
    z[has_depth] = z_surface[has_depth] + radius
    sigma[has_depth] = np.maximum(0.003, cfg.depth_noise_k * z[has_depth] ** 2)
    width_only = seen & ~has_depth
    z[width_only] = 2 * radius * cam.fx / width[width_only]
    sigma[width_only] = np.maximum(0.01, z[width_only] / width[width_only])     # one pixel of width error

    use = np.isfinite(z)
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(u), np.diff(v)))]  # pixel arc length along the chain
    pos_ok = seen
    dense_s = np.arange(s[0], s[-1], 1.0)
    u_fit = _fit(s[pos_ok], u[pos_ok], np.full(pos_ok.sum(), 1 / 0.7))
    v_fit = _fit(s[pos_ok], v[pos_ok], np.full(pos_ok.sum(), 1 / 0.7))
    z_fit = _fit(s[use], z[use], 1 / sigma[use])
    centerline = curves.resample(cam.to_points(u_fit(dense_s), v_fit(dense_s), z_fit(dense_s)), 0.004)
    timings["trace_lift"] = (time.perf_counter() - t0) * 1e3

    if plane.height(centerline[:1])[0] > plane.height(centerline[-1:])[0]:    # lower end is the base
        centerline = centerline[::-1]
    donut_index = int(np.argmin(np.linalg.norm(centerline - donut.centre, axis=1)))
    quality = dict(seen_fraction=float(seen.mean()), depth_fraction=float(has_depth.sum() / max(seen.sum(), 1)),
                   radius_source=source, mask_pixels=int(mask.sum()))
    return TubeEstimate("B-silhouette", centerline, donut_index, radius, False, quality, timings)
