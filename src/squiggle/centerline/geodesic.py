"""Estimators 'geodesic' (approach 2) and 'geodesic_wide' (approach 3's settings): the rod = the 3D points connected to the donut,
ordered by distance ALONG the surface. No height sweep, no prediction, so loops, horizontal runs and overhangs work.
1 voxelise the candidate points (3 mm, drop single-pixel voxels), 2 link voxels < 7 mm apart, keep the component holding the seeds near the donut axis,
3 geodesic distance (Dijkstra) from the seeds, 4 cut into 4 mm arc-length bins (one cross-section each; if a bin splits keep the piece nearest the previous),
5 per bin: tangent from neighbours, view-ray-aware cylinder correction (pi/4 r toward the deeper side).
Breaks on occlusion gaps (graph disconnects) and a rod pointing at the camera."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from ..registry import ESTIMATORS
from ..types import Centerline, DonutPose, ObjectSpec, Observation

VOX, LINK, BIN, MIN_PTS = 0.003, 0.007, 0.004, 2
PI4 = np.pi / 4


def geodesic_track(P, Q, ok, ux, uy, rad, top, floor_h=None, excl=None, max_h=0.5, max_lat=0.5, seed_frac=0.5) -> Centerline:
    floor_h = top + 0.005 if floor_h is None else floor_h
    h, lat = Q[..., 2], np.hypot(Q[..., 0] - ux, Q[..., 1] - uy)
    sel = ok & (h > floor_h) & (h < top + max_h) & (lat < max_lat)
    if excl is not None: sel &= ~excl
    pix = np.flatnonzero(sel.ravel())
    if len(pix) < 50: return Centerline(np.zeros((0, 3)), meta=dict(failed="too few candidate points"))
    X = P.reshape(-1, 3)[pix]
    key = np.floor(X / VOX).astype(np.int64); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
    nodes = np.zeros((len(cnt), 3)); np.add.at(nodes, inv, X); nodes /= cnt[:, None]
    good = cnt >= MIN_PTS; gi = np.cumsum(good) - 1
    nodes, cnt = nodes[good], cnt[good]; keep_px = good[inv]; inv = gi[inv]
    pr = cKDTree(nodes).query_pairs(LINK, output_type="ndarray"); w = np.linalg.norm(nodes[pr[:, 0]] - nodes[pr[:, 1]], axis=1)
    G = coo_matrix((np.r_[w, w], (np.r_[pr[:, 0], pr[:, 1]], np.r_[pr[:, 1], pr[:, 0]])), shape=(len(nodes),) * 2).tocsr()
    q = np.zeros((len(nodes), 3)); np.add.at(q, inv[keep_px], Q.reshape(-1, 3)[pix][keep_px]); q /= cnt[:, None]
    nlat = np.hypot(q[:, 0] - ux, q[:, 1] - uy)
    cand = nlat < seed_frac * rad                                                           # nodes over the donut's hole
    seed = np.flatnonzero(cand & (q[:, 2] < q[cand, 2].min() + 0.01)) if cand.any() else np.array([], int)   # the lowest centimetre of them
    if len(seed) == 0: seed = np.argsort(nlat + 10 * (q[:, 2] - top))[:5]
    ncomp, lab = connected_components(G, directed=False)
    inrod = lab == np.bincount(lab[seed]).argmax(); seed = seed[inrod[seed]]
    g = dijkstra(G, directed=False, indices=seed, min_only=True); g[~inrod] = np.inf
    ok_px = keep_px & inrod[inv]
    cl, arc, flags, used = [], [], [], np.zeros(len(pix), bool); prev = None
    for k in range(int(np.nanmax(g[np.isfinite(g)]) / BIN) + 1):
        nid = np.flatnonzero((g >= k * BIN) & (g < (k + 1) * BIN))
        if len(nid) < 2: continue
        nc, sl = connected_components(G[nid][:, nid], directed=False)
        if nc > 1:                                                                          # branch / touching object: keep the piece nearest the previous point
            cen = np.array([np.average(nodes[nid[sl == c]], 0, weights=cnt[nid[sl == c]]) for c in range(nc)])
            pick = np.argmin(np.linalg.norm(cen - prev, axis=1)) if prev is not None else np.argmax(np.bincount(sl))
            nid = nid[sl == pick]
        pts = np.flatnonzero(np.isin(inv, nid) & ok_px)
        c = np.average(nodes[nid], 0, weights=cnt[nid]); prev = c
        cl.append((c, pts)); arc.append((k + 0.5) * BIN); flags.append(nc); used[pts] = True
    if not cl: return Centerline(np.zeros((0, 3)), meta=dict(failed="no bins"))
    C = np.array([c for c, _ in cl]); T = np.zeros_like(C)
    for i in range(len(C)):
        a, b = max(i - 3, 0), min(i + 3, len(C) - 1); T[i] = C[b] - C[a]
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    out, rr, degenerate = [], [], 0
    for i, (c, pts) in enumerate(cl):
        v = c / np.linalg.norm(c); n_ = v - (v @ T[i]) * T[i]
        if np.linalg.norm(n_) < 0.3: out.append(c); rr.append(np.nan); degenerate += 1; continue   # tube points at the camera: skip the correction
        n_ /= np.linalg.norm(n_); s = np.cross(T[i], n_); s /= np.linalg.norm(s)
        d = X[pts] - c; a = d @ s; lo, hi = np.percentile(a, [2, 98]); r = (hi - lo) / 2
        out.append(c + (lo + hi) / 2 * s + (PI4 * r + np.average(d @ n_)) * n_); rr.append(r)
    rod = np.zeros(ok.shape, bool); rod.ravel()[pix[used]] = True
    return Centerline(np.array(out), np.array(rr), dict(arc=np.array(arc), multi=np.array(flags), degenerate=degenerate, nodes=len(nodes), components=ncomp), rod)


@ESTIMATORS.register("geodesic")
def geodesic(obs: Observation, donut: DonutPose, spec: ObjectSpec) -> Centerline:
    """Approach 2 settings: candidates start 5 mm above the donut top, seeds within half the donut radius of its axis."""
    Q = donut.frame.coords(obs.points())
    return geodesic_track(obs.points(), Q, obs.valid, *donut.xy, donut.radius, donut.top, excl=donut.body)


@ESTIMATORS.register("geodesic_wide")
def geodesic_wide(obs: Observation, donut: DonutPose, spec: ObjectSpec) -> Centerline:
    """Approach 3 settings (used with the colour-free locator): candidates 8 mm above the plane outside the donut body, seeds anywhere over the donut footprint."""
    Q = donut.frame.coords(obs.points()); sH = spec.donut_thickness / 0.02
    return geodesic_track(obs.points(), Q, obs.valid, *donut.xy, donut.radius, donut.top, floor_h=0.008 * sH, excl=donut.body, seed_frac=1.0)
