"""Method A2: find the tube as the cheapest path through the whole point cloud, instead of tracing step by step.

Method A walks along the tube and gives up at the first long depth gap. Here every candidate point is a node in a
graph. Neighbouring points are joined cheaply. Points further apart (a gap, up to ~9 cm) are joined at a higher cost,
but only if both look like part of a thin straight-ish piece and the link lines up with both of their directions, so
the path can jump a missing patch of tube but not cut across to another loop. The cheapest path from the donut to the
farthest reachable point is the tube; the path that ends low at the table is the base side.

This is the idea behind vessel tracking in medical images (tubular filter + minimal path).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import curves
from .estimates import TubeEstimate
from .geometry import Donut, unit
from .scaling import scaled
from .scene import Frame, Plane, SceneConfig, fit_plane, order_base_to_tip, tube_candidates, tube_start_points
from .tube_depth import centre_on_tube


@dataclass
class GlobalConfig:
    voxel: float = 0.006            # points are merged into voxels this big (m)
    local_edge: float = 0.0105      # points closer than this are neighbours on the same tube (below the 12 mm clearance
                                    # that separates different passes of the tube)
    gap_edge: float = 0.09          # longest jump over missing data (m)
    gap_cost: float = 2.0           # a jump costs this many times its length
    max_angle_deg: float = 45.0     # a jump must line up with both end directions within this angle
    min_linearity: float = 0.6      # both ends of a jump must look like a thin line (0 = blob, 1 = line)
    tangent_k: int = 16             # neighbours used for each point's local direction
    tangent_radius: float = 0.025   # ... but only those within this distance (m)
    start_offset: float = 0.03      # start this far beyond the donut centre along its axis (m)
    source_radius: float = 0.05     # every point this close to the start can be where the path begins
    radius_guess: float = 0.009
    smooth_sigma: float = 0.004
    window: float = 0.02            # points within this distance of a path node are used to centre it (m)
    radius_limits: tuple = (0.003, 0.016)   # accepted range of the per-node radius estimate (m)
    radius_clip: tuple = (0.004, 0.015)     # range of the final radius (m)
    # every length above is for the full-size donut; trace_tube_global multiplies them by donut.scale


def _voxel_centroids(points: np.ndarray, size: float) -> np.ndarray:
    keys = np.floor(points / size).astype(np.int64)
    keys -= keys.min(axis=0)
    span = keys.max(axis=0) + 1
    flat = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
    _, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    return np.stack([np.bincount(inverse, points[:, j]) for j in range(3)], axis=1) / counts[:, None]


def _local_directions(nodes: np.ndarray, k: int, radius: float):
    """Principal direction and 'linearity' (0 blob .. 1 line) of the neighbourhood of every node."""
    dist, idx = cKDTree(nodes).query(nodes, k=min(k, len(nodes)))
    close = (dist <= radius)[..., None]
    count = close.sum(axis=1)
    nb = nodes[idx]
    mean = (nb * close).sum(axis=1) / np.maximum(count, 1)
    rel = (nb - mean[:, None, :]) * close
    cov = np.einsum("nki,nkj->nij", rel, rel) / np.maximum(count, 1)[..., None]
    vals, vecs = np.linalg.eigh(cov)                       # ascending eigenvalues
    linearity = (vals[:, 2] - vals[:, 1]) / np.maximum(vals[:, 2], 1e-12)
    linearity[count[:, 0] < 5] = 0.0
    return vecs[:, :, 2], linearity


def _build_edges(nodes, direction, linearity, cfg: GlobalConfig):
    """(i, j, cost) for neighbour links and for direction-gated gap jumps."""
    pairs = cKDTree(nodes).query_pairs(cfg.gap_edge, output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]
    step = nodes[j] - nodes[i]
    length = np.linalg.norm(step, axis=1)
    along = step / np.maximum(length, 1e-9)[:, None]
    cos_min = np.cos(np.deg2rad(cfg.max_angle_deg))
    near = length <= cfg.local_edge
    jump = (~near & (linearity[i] >= cfg.min_linearity) & (linearity[j] >= cfg.min_linearity)
            & (np.abs((along * direction[i]).sum(axis=1)) >= cos_min)
            & (np.abs((along * direction[j]).sum(axis=1)) >= cos_min))
    keep = near | jump
    return i[keep], j[keep], length[keep] * np.where(near[keep], 1.0, cfg.gap_cost), near[keep]


def _split_paths(nodes, edges, starts, cfg: GlobalConfig):
    """Search from both sides of the donut at once. Every node joins the side that reaches it more cheaply (the graph
    is split at the donut, so the forward path cannot hop over the ring and run down the base). Each side's path
    goes to its farthest node. Returns two node-index arrays (empty if a side has no nearby points) and the jumps."""
    i, j, cost, _ = edges
    n = len(nodes)
    rows, cols, vals = [i, j], [j, i], [cost, cost]
    for side, start in enumerate(starts):                      # one virtual source node per side
        to_start = np.linalg.norm(nodes - start, axis=1)
        near = np.flatnonzero(to_start < cfg.source_radius)
        rows.append(np.full(len(near), n + side))
        cols.append(near)
        vals.append(to_start[near] * cfg.gap_cost)
    graph = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n + 2, n + 2))
    dist, pred = dijkstra(graph, directed=False, indices=[n, n + 1], return_predecessors=True)
    dist = dist[:, :n]
    owner = dist.argmin(axis=0)                                # which side reaches each node first
    paths, jumps = [], 0
    for side in range(2):
        mine = np.where((owner == side) & np.isfinite(dist[side]), dist[side], -1.0)
        if mine.max() <= 0:
            paths.append(np.zeros(0, dtype=int))
            continue
        path = [int(mine.argmax())]
        while pred[side][path[-1]] != n + side:
            path.append(int(pred[side][path[-1]]))
        path = np.array(path[::-1])
        jumps += int(np.sum(np.linalg.norm(np.diff(nodes[path], axis=0), axis=1) > cfg.local_edge))
        paths.append(path)
    return paths, jumps


def _centre_path(path_points, candidates, tree, radius_guess, cfg):
    """Move surface-voxel path points onto the tube axis (same centering as Method A). Returns (points, radius)."""
    k = len(path_points)
    tangent = np.array([unit(path_points[min(i + 3, k - 1)] - path_points[max(i - 3, 0)]) if k > 1 else [0, 0, 1.0]
                        for i in range(k)])
    shifts, widths = [], []
    for radius in (radius_guess, None):
        shifts, widths = [], []
        for p, t in zip(path_points, tangent):
            near = tree.query_ball_point(p, cfg.window)
            if len(near) < 6:
                shifts.append(np.zeros(3))
                continue
            offset, half = centre_on_tube(candidates[near] - p, p, t, radius or radius_guess)
            shifts.append(offset)
            if half is not None and cfg.radius_limits[0] < half < cfg.radius_limits[1]:
                widths.append(half)
        if radius is None:
            break
        radius_guess = float(np.clip(np.median(widths), *cfg.radius_clip)) if widths else radius_guess
    return path_points + np.array(shifts), radius_guess


def trace_tube_global(frame: Frame, donut: Donut, cfg: GlobalConfig | None = None, scene_cfg: SceneConfig | None = None,
                      plane: Plane | None = None, rng: np.random.Generator | None = None) -> TubeEstimate:
    cfg = cfg or scaled(GlobalConfig(), donut.scale, "voxel", "local_edge", "gap_edge", "tangent_radius", "start_offset", "source_radius",
                        "radius_guess", "smooth_sigma", "window", "radius_limits", "radius_clip")
    scene_cfg = scene_cfg or SceneConfig()
    rng = rng or np.random.default_rng(0)
    timings = {}
    t0 = time.perf_counter()
    plane = plane or fit_plane(frame, rng)
    candidates = tube_candidates(frame, donut, plane, scene_cfg)
    timings["crop"] = (time.perf_counter() - t0) * 1e3
    if len(candidates) < 50:
        return TubeEstimate("A2-global", donut.centre[None], 0, cfg.radius_guess, False,
                            {"failed": "fewer than 50 candidate points"}, timings)

    t0 = time.perf_counter()
    nodes = _voxel_centroids(candidates, cfg.voxel)
    direction, linearity = _local_directions(nodes, cfg.tangent_k, cfg.tangent_radius)
    edges = _build_edges(nodes, direction, linearity, cfg)
    timings["graph"] = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    starts = [start for start, _ in tube_start_points(donut, cfg.start_offset)]
    node_paths, jumps = _split_paths(nodes, edges, starts, cfg)
    paths = [nodes[p] if len(p) else st[None] for p, st in zip(node_paths, starts)]
    base_half, tip_half = order_base_to_tip(paths[0], paths[1], plane)
    tree = cKDTree(candidates)
    base_half, r_base = _centre_path(base_half, candidates, tree, cfg.radius_guess, cfg)
    tip_half, r_tip = _centre_path(tip_half, candidates, tree, cfg.radius_guess, cfg)
    centerline = curves.smooth(np.vstack([base_half[::-1], tip_half]), cfg.smooth_sigma)
    donut_index = int(np.argmin(np.linalg.norm(centerline - donut.centre, axis=1)))
    timings["path"] = (time.perf_counter() - t0) * 1e3

    quality = dict(nodes=len(nodes), jumps=jumps, tip_nodes=len(tip_half), base_nodes=len(base_half))
    base_end = plane.height(base_half[-1:])[0]
    return TubeEstimate("A2-global", centerline, donut_index, float(np.clip(np.mean([r_base, r_tip]), *cfg.radius_clip)),
                        bool(base_end < 0.03), quality, timings)
