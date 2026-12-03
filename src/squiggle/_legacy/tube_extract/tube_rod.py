"""Method R (rod): follow the tube's footprint in the depth image, starting from the donut's *centre* only.

Why: the other methods start from the donut's fitted axis and torus surface. On the real objects (a stand-in ring that is not the
STL torus, and a thin black rod) that pose is off by tens of degrees, so they start beside the rod and find nothing. This method needs
only a rough ring centre:

1. Support plane: the base plate or table the tube stands on. RANSAC on the depth within `plane_radius` of the donut, only accepting
   planes parallel (within 20 degrees) to the scene's dominant plane, so a far wall or a box side is not mistaken for it. If the donut
   is far up the tube and no plate is in reach, the dominant plane is used.
2. Candidates: pixels with depth above that plane, outside a ball around the donut centre and within reach.
3. The candidate components that touch the ball are the tube (one per side the tube leaves the donut). In each, the geodesic
   (shortest path inside the mask) from the pixel nearest the donut to the farthest pixel is the tube's course; the path is pulled to the
   middle of the band by a cost that is low where the distance to the mask edge is large.
4. Lift the path to 3D with the measured depth (+ 0.866 radius towards the axis), smooth, resample every 4 mm. The side whose far
   end is higher above the support plane is the free end.
Radius: half the band width, corrected for the depth blur that widens thin objects at the edges.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from . import curves
from .estimates import TubeEstimate
from .geometry import Donut
from .scaling import scaled
from .scene import Frame, Plane, fit_plane


@dataclass
class RodConfig:
    ball: float = 0.070            # points this close to the donut centre are the donut, not the tube (m, full size)
    reach: float = 0.60            # only look this far from the donut (m, full size)
    plane_radius: float = 0.28     # points this close to the donut define the local support plane (m, full size)
    min_height: float = 0.012      # tube points are at least this far above the plane (m, full size)
    plane_tol: float = 0.003       # plane inlier distance (m, sensor property, not scaled)
    plane_near: float = 0.12       # the support plane passes this close to the donut centre: the ring sits on it (m, not scaled)
    edge_jump: float = 0.02        # neighbouring pixels whose depth differs by more than this are an object boundary (m, sensor property)
    plane_min_inliers: int = 400   # ... and have at least this many points, else use the dominant plane
    min_pixels: int = 25           # ignore components smaller than this
    blur_px: float = 0.0           # depth blur widens thin objects on real cameras; subtracting it risks under-estimating the radius
    radius_limits: tuple = (0.003, 0.020)
    step: float = 0.004
    smooth_sigma: float = 0.0025   # (m, full size) the spline may move nodes by this much rms: keep it near the real node noise or bends get cut


def _support_plane(points: np.ndarray, dominant: Plane, cfg: RodConfig, rng, near: np.ndarray | None = None) -> Plane:
    """The surface the donut sits on: the best local RANSAC plane that passes just below the donut centre `near` (0 to `plane_near` under it, on the camera side), else
    (donut far up the tube, no surface in reach) the dominant plane. The dominant plane is not used to pick it: it can be a wall."""
    if len(points) < cfg.plane_min_inliers:
        return dominant
    pts = points[rng.choice(len(points), min(len(points), 5000), replace=False)]
    tri = pts[rng.integers(0, len(pts), (400, 3))]                           # 400 random triples = 400 candidate planes
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1)
    normal = normal / np.maximum(length, 1e-12)[:, None]
    normal = normal * np.where(np.einsum("ij,ij->i", normal, tri[:, 0]) > 0, -1.0, 1.0)[:, None]      # the normal points towards the camera
    offset = -(normal * tri[:, 0]).sum(axis=1)
    keep = length > 1e-9
    if near is not None:
        above = normal @ near + offset                                       # the ring is on the camera side of the surface it sits on
        keep &= (above > -0.01) & (above < cfg.plane_near)
    if not keep.any():
        return dominant
    normal, offset = normal[keep], offset[keep]
    counts = (np.abs(pts @ normal.T + offset) < cfg.plane_tol).sum(axis=0)
    for k in np.argsort(-counts)[:20]:                                       # best-supported first; skip planes that are only a line of points
        if counts[k] * len(points) / len(pts) < cfg.plane_min_inliers:
            break
        inliers = pts[np.abs(pts @ normal[k] + offset[k]) < cfg.plane_tol]
        centre = inliers.mean(axis=0)
        sv = np.linalg.svd(inliers - centre, full_matrices=False)
        if sv[1][1] < 0.35 * sv[1][0]:                                       # a rod seen edge-on fits any plane through its line
            continue
        refit = sv[2][2] * np.where(sv[2][2] @ centre > 0, -1.0, 1.0)          # least-squares refit; normal towards the camera
        return Plane(refit, float(-refit @ centre))
    return dominant


def support_plane(frame: Frame, near: np.ndarray, scale: float = 1.0, rng=None) -> Plane:
    """The surface under the tube/ring near the 3D point `near` (see the module doc)."""
    rng = rng or np.random.default_rng(0)
    cfg = scaled(RodConfig(), scale, "plane_radius")
    cam = frame.camera
    pts = cam.depth_to_points(frame.depth_m, cam.window_around(near, cfg.plane_radius))
    return _support_plane(pts[np.linalg.norm(pts - near, axis=1) < cfg.plane_radius], fit_plane(frame, rng), cfg, rng, near)


def _geodesic(mask: np.ndarray, start: tuple, weight: np.ndarray):
    """Shortest-path distances and predecessors from `start` over the 8-connected pixels of `mask`; edge cost = step length *
    mean weight of its two pixels."""
    ys, xs = np.nonzero(mask)
    index = -np.ones(mask.shape, int)
    index[ys, xs] = np.arange(len(ys))
    rows, cols, costs = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx
        inside = (y2 < mask.shape[0]) & (x2 >= 0) & (x2 < mask.shape[1])
        j = np.full(len(ys), -1)
        j[inside] = index[y2[inside], x2[inside]]
        ok = j >= 0
        rows.append(np.arange(len(ys))[ok])
        cols.append(j[ok])
        costs.append(np.hypot(dy, dx) * 0.5 * (weight[ys[ok], xs[ok]] + weight[y2[inside][j[inside] >= 0], x2[inside][j[inside] >= 0]]))
    graph = coo_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(len(ys),) * 2)
    dist, pred = dijkstra(graph, directed=False, indices=int(index[start]), return_predecessors=True)
    return ys, xs, dist, pred


def _course(mask: np.ndarray, start: tuple):
    """Pixels from `start` to the farthest pixel of the mask, following the middle of the band."""
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    _, xs0, plain, _ = _geodesic(mask, start, np.ones(mask.shape))
    far = int(np.nanargmax(np.where(np.isfinite(plain), plain, -1)))              # the end: farthest by plain pixel steps
    ys, xs, dist, pred = _geodesic(mask, start, 1.0 / (dt + 0.5) ** 2 * 4 + 0.2)
    path, k = [], far
    while k >= 0:
        path.append((ys[k], xs[k]))
        k = pred[k]
    return np.array(path[::-1]), dt


def trace_tube_rod(frame: Frame, donut: Donut, cfg: RodConfig | None = None, scene_cfg=None, rng=None) -> TubeEstimate:
    cfg = scaled(cfg or RodConfig(), donut.scale, "ball", "reach", "plane_radius", "min_height", "smooth_sigma")
    rng = rng or np.random.default_rng(0)
    t0 = time.perf_counter()
    cam, depth, c = frame.camera, frame.depth_m, donut.centre
    fail = lambda why: TubeEstimate("R-rod", c[None], 0, 0.005, False, {"failed": why, "trust_donut_axis": False})

    v, u = np.mgrid[0:cam.height, 0:cam.width]
    valid = depth > 0
    P = np.zeros((cam.height, cam.width, 3))
    P[valid] = cam.to_points(u[valid], v[valid], depth[valid])
    dist = np.linalg.norm(P - c, axis=-1)

    plane = _support_plane(P[valid & (dist < cfg.plane_radius)], fit_plane(frame, rng), cfg, rng, c)
    height = np.zeros(depth.shape)
    height[valid] = plane.height(P[valid])
    cand = valid & (dist > cfg.ball) & (dist < cfg.reach) & (height > cfg.min_height)
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    hi = cv2.dilate(np.where(valid, depth, 0).astype(np.float32), np.ones((3, 3), np.uint8))       # depth jumps cut the mask: a rod in front of a
    lo = cv2.erode(np.where(valid, depth, 9).astype(np.float32), np.ones((3, 3), np.uint8))        # wall must not join the wall's pixels
    cand &= ~((hi - lo > cfg.edge_jump) & (hi > 0) & (lo < 9))
    n, labels = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    near_ball = valid & (dist < cfg.ball + 0.02 * donut.scale + 0.01)

    best = None
    for sign in (1.0, -1.0):                                          # the tube leaves the ring along its axis, one way or the other
        mouth = c + sign * donut.axis * cfg.ball                      # where it emerges
        for lab in range(1, n):
            comp = labels == lab
            if comp.sum() < cfg.min_pixels or not (comp & near_ball).any():
                continue
            cy, cx = np.nonzero(comp & near_ball)
            k = np.linalg.norm(P[cy, cx] - mouth, axis=1).argmin()
            if np.linalg.norm(P[cy[k], cx[k]] - mouth) > 0.04 * donut.scale + 0.02:
                continue                                              # this component does not come out of that side of the ring
            px, dt = _course(comp, (cy[k], cx[k]))
            score = float(plane.height(P[px[-1][0], px[-1][1]][None])[0])
            if best is None or score > best[0]:
                best = (score, px, dt)
    if best is None:
        return fail("no tube-like structure leaves the donut (check the donut centre and the camera settings)")
    _, px, dt = best

    # lift the pixel path to 3D: smooth the pixel track, take the measured depth, move one radius behind the visible surface
    k = max(3, len(px) // 40)
    track = np.stack([np.convolve(np.pad(px[:, i].astype(float), k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid") for i in (1, 0)], axis=1)
    z = np.array([np.median(depth[max(int(y) - 1, 0):int(y) + 2, max(int(x) - 1, 0):int(x) + 2][depth[max(int(y) - 1, 0):int(y) + 2, max(int(x) - 1, 0):int(x) + 2] > 0]) for x, y in track])
    half_width_px = np.maximum(np.median(dt[px[:, 0], px[:, 1]]) - cfg.blur_px, 1.0)
    lo, hi = (r * donut.scale for r in RodConfig().radius_limits)
    radius = float(np.clip(half_width_px * np.median(z) / cam.fx, lo, hi))
    if scene_cfg is not None and scene_cfg.tube_radius:
        radius = scene_cfg.tube_radius                                 # known from the spec: beats the band-width estimate (about 20 % high)
    # is the traced end a real end? Past a real end the depth shows the background; if it shows holes, the tube may go on unseen.
    ex, ey = int(track[-1, 0]), int(track[-1, 1])
    at_border = min(ex, ey, cam.width - 1 - ex, cam.height - 1 - ey) < 12
    ring = np.zeros_like(valid)
    cv2.circle(ring.view(np.uint8), (ex, ey), 12, 1, -1)
    near_tube = cv2.dilate((labels == labels[px[-1][0], px[-1][1]]).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    around = ring & ~near_tube
    missing = float((~valid[around]).mean()) if around.any() else 0.0
    path = cam.to_points(track[:, 0], track[:, 1], z + 0.866 * radius)
    path = curves.smooth(curves.resample(path, cfg.step), cfg.smooth_sigma, cfg.step)
    nearest = int(np.linalg.norm(path - c, axis=1).argmin())
    # Start at the ring centre, go straight up (along the plate normal) to the height where the rod trace begins, then follow the rod.
    p0 = path[nearest]
    rise = max(float(plane.height(p0[None])[0] - plane.height(c[None])[0]), 0.0)
    path = np.vstack([c, c + plane.normal * rise, path[nearest:]])
    top_gap = (scene_cfg.rod_height - float(plane.height(path[-1:])[0])) if scene_cfg is not None and scene_cfg.rod_height else 0.0
    if 0.004 < top_gap < 0.04:                                               # the free end is a little below the rod's known height (the thin last
        path = np.vstack([path, path[-1] + plane.normal * np.arange(cfg.step, top_gap, cfg.step)[:, None]])   # stretch has no depth): finish it straight up
    return TubeEstimate("R-rod", path, 0, radius, False,
                        {"trust_donut_axis": False, "length_mm": float(len(path) * cfg.step * 1e3), "missing_past_end": round(missing, 2),
                         **({"warning": "the tube runs off the edge of the image: move the camera back or tilt it up"} if at_border else
                            {"warning": "tube end is next to missing depth: the tube may continue (try the IR projector on / default preset)"} if missing > 0.25 else {})},
                        {"total": (time.perf_counter() - t0) * 1e3})
