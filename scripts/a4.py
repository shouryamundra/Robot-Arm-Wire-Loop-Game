"""a4 (was a3_split): a3-roi plus a depth-jump split. Inside the box, only pixels that can be reached from the rod base without a jump in depth are candidates for the rod,
so a thing close to the rod but separated from it in the image never enters the graph. Colour-free; FFS depth in, ring poses out (camera frame).

    python scripts/a4.py data/recordings/d435/comp --spec specs/tape_roll.json -o traj.csv

Input, spec, output CSV and frame are the same as scripts/a3_roi.py. A pixel jump is JUMP metres between neighbours; the start pixels are the lowest ones just over the donut.
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

VOX, LINK, BIN = 0.003, 0.007, 0.004        # voxel size, max voxel link, arc-length step (m)
JUMP = 0.004                                # neighbouring pixels further apart in depth than this are not joined (m)


# ---------- geometry helpers ----------
def backproject(z, K):
    v, u = np.mgrid[:z.shape[0], :z.shape[1]].astype(np.float32)
    return np.dstack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])


def ransac_plane(X, thr=0.004, iters=800, seed=0):
    """Dominant plane of (N,3) points -> (unit normal, point on plane), refit on the inliers."""
    rng, best = np.random.default_rng(seed), (0, None)
    for _ in range(iters):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9: continue
        n /= np.linalg.norm(n)
        cnt = (np.abs((X - a) @ n) < thr).sum()
        if cnt > best[0]: best = (cnt, (n, a))
    n, a = best[1]
    inl = X[np.abs((X - a) @ n) < thr]
    c = inl.mean(0)
    return np.linalg.svd(inl - c, full_matrices=False)[2][2], c


def plane_frame(n, c):
    """Rows e1, e2, up (up points toward the camera). coords = (P - c) @ A.T."""
    n = -n if n @ -c < 0 else n
    e1 = np.cross(n, [0, 0, 1.0]); e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(n, e1), n])


def planes(X, count=6, thr=0.004):
    """Sequential RANSAC, largest first, yields (A, c). The plate is not always the biggest plane (a wall can be)."""
    rest = np.ones(len(X), bool)
    for k in range(count):
        n, c = ransac_plane(X[rest][::5], thr, seed=k)
        inl = (np.abs((X - c) @ n) < 1.5 * thr) & rest
        if inl.sum() < 3000: return
        c = X[inl].mean(0); n = np.linalg.svd(X[inl] - c, full_matrices=False)[2][2]
        rest &= ~inl
        yield plane_frame(n, c), c


# ---------- donut from size and shape ----------
def ring_kernel(r0, r1, cell):
    k = int(np.ceil(r1 / cell)); yy, xx = np.mgrid[-k:k + 1, -k:k + 1]; rr = np.hypot(xx, yy) * cell
    m = ((rr >= r0) & (rr <= r1)).astype(np.float32)
    return m / m.sum()


def donuts_on_plane(Q, outer_r, thickness, peaks=6):
    """Template-match a disc of the donut radius: filled inside, empty just outside, flat top at donut height, plate visible around it.
    Q = plane coordinates (N,3). Lengths scale from the tape roll the constants were tuned on (R 35 mm, 20 mm tall)."""
    sR, sH = outer_r / 0.035, thickness / 0.02
    cell, lo, hi = 0.003 * sR, 0.008 * sH, 0.035 * sH
    S = int(1.6 / cell) + 1
    Q = Q[(np.abs(Q[:, 0]) < 0.8) & (np.abs(Q[:, 1]) < 0.8)]

    def raster(q):
        ij = np.floor((q[:, :2] + 0.8) / cell).astype(int)
        im = np.zeros((S, S), np.float32); im[ij[:, 1], ij[:, 0]] = 1
        return im
    conv = lambda im, k: cv2.filter2D(im, -1, k, borderType=cv2.BORDER_CONSTANT)
    q = Q[(Q[:, 2] > lo) & (Q[:, 2] < hi)]                       # points just above the plane
    above, floor = raster(q), raster(Q[np.abs(Q[:, 2]) < 0.004])
    score, radius = np.full((S, S), -9, np.float32), np.zeros((S, S), np.float32)
    for R in np.arange(0.026 * sR, 0.044 * sR + 1e-6, cell):
        fill, outside = conv(above, ring_kernel(0, R, cell)), conv(above, ring_kernel(R, R + 0.012 * sR, cell))
        s = np.where(fill < 0.25, -9, fill - outside)
        better = s > score; score[better], radius[better] = s[better], R
    out = []
    for _ in range(peaks):
        y, x = np.unravel_index(score.argmax(), score.shape)
        if score[y, x] <= 0: break
        R, match = float(radius[y, x]), float(score[y, x])
        ux, uy = x * cell - 0.8 + cell / 2, y * cell - 0.8 + cell / 2
        sup = int(round(25 * 0.003 / cell)); score[max(y - sup, 0):y + sup + 1, max(x - sup, 0):x + sup + 1] = -9
        h = q[np.hypot(q[:, 0] - ux, q[:, 1] - uy) < R, 2]
        if len(h) < 50: continue
        hist, edges = np.histogram(h, bins=np.arange(lo, hi + 1e-4, 0.002 * sH))
        top = edges[hist.argmax()] + 0.001 * sH
        flat = hist.max() / len(h)
        base = float(conv(floor, ring_kernel(R + 0.01 * sR, R + 0.05 * sR, cell))[y, x])
        top = float(np.median(h[np.abs(h - top) < 0.003 * sH]))
        if 0.012 * sH <= top <= 0.030 * sH and flat > 0.12 and base > 0.3:
            out.append((match * flat * base, ux, uy, R, top))
    return out


def find_donut(P, outer_r, thickness):
    """Best (plane, disc) over all candidate planes -> (A, c, ux, uy, radius, top)."""
    best = None
    for A, c in planes(P):
        for score, ux, uy, R, top in donuts_on_plane((P - c) @ A.T, outer_r, thickness):
            if best is None or score > best[0]: best = (score, A, c, ux, uy, R, top)
    if best is None: raise RuntimeError("no donut-sized flat ring found on any plane")
    return best[1:]


# ---------- rod: points connected to the donut, ordered by distance along the surface ----------
def tangents(C, k=3):
    T = np.array([C[min(i + k, len(C) - 1)] - C[max(i - k, 0)] for i in range(len(C))])
    return T / np.linalg.norm(T, axis=1, keepdims=True)


def trace_rod(X, Q, ux, uy, rad, top, floor_h, body, max_h, max_w):
    """X = camera-frame points, Q = the same in plane coordinates, body = points belonging to the donut.
    Candidates lie in a box: below top + max_h and within max_w of the donut axis. Returns (centerline, rod radius)."""
    lat = np.hypot(Q[:, 0] - ux, Q[:, 1] - uy)
    sel = (Q[:, 2] > floor_h) & (Q[:, 2] < top + max_h) & (lat < max_w) & ~body
    X, Q = X[sel], Q[sel]
    # voxelise, drop single-point voxels
    key = np.floor(X / VOX).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    keep = cnt[inv.ravel()] >= 2
    X, Q, key = X[keep], Q[keep], key[keep]
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); cnt = np.bincount(inv)
    nodes, qn = np.zeros((len(cnt), 3)), np.zeros((len(cnt), 3))
    np.add.at(nodes, inv, X); np.add.at(qn, inv, Q); nodes /= cnt[:, None]; qn /= cnt[:, None]
    # graph of voxels closer than LINK; seeds = lowest centimetre of the voxels over the donut
    pairs = cKDTree(nodes).query_pairs(LINK, output_type="ndarray")
    w = np.linalg.norm(nodes[pairs[:, 0]] - nodes[pairs[:, 1]], axis=1)
    G = coo_matrix((np.r_[w, w], (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), shape=(len(nodes),) * 2).tocsr()
    over = np.hypot(qn[:, 0] - ux, qn[:, 1] - uy) < rad
    if not over.any(): raise RuntimeError("no rod above the donut")
    seeds = np.flatnonzero(over & (qn[:, 2] < qn[over, 2].min() + 0.01))
    _, comp = connected_components(G, directed=False)
    inrod = comp == np.bincount(comp[seeds]).argmax()
    g = dijkstra(G, directed=False, indices=seeds[inrod[seeds]], min_only=True); g[~inrod] = np.inf
    # one cross-section per BIN of arc length
    cl, prev = [], None
    for k in range(int(g[np.isfinite(g)].max() / BIN) + 1):
        nid = np.flatnonzero((g >= k * BIN) & (g < (k + 1) * BIN))
        if len(nid) < 2: continue
        nc, lab = connected_components(G[nid][:, nid], directed=False)
        if nc > 1:                                       # touching object / branch: keep the piece nearest the previous point
            cen = np.array([np.average(nodes[nid[lab == c]], 0, weights=cnt[nid[lab == c]]) for c in range(nc)])
            nid = nid[lab == (np.argmin(np.linalg.norm(cen - prev, axis=1)) if prev is not None else np.bincount(lab).argmax())]
        c = prev = np.average(nodes[nid], 0, weights=cnt[nid])
        cl.append((c, np.flatnonzero(np.isin(inv, nid))))
    T = tangents(np.array([c for c, _ in cl]))
    # the camera sees only the near side of the tube: centre = middle of the visible width, pushed to the far side by pi/4 r
    out, radii = [], []
    for (c, pts), t in zip(cl, T):
        v = c / np.linalg.norm(c); n = v - (v @ t) * t   # n = view direction across the rod
        if np.linalg.norm(n) < 0.3: out.append(c); continue   # rod points at the camera: no correction
        n /= np.linalg.norm(n); s = np.cross(t, n)
        d = X[pts] - c; lo, hi = np.percentile(d @ s, [2, 98]); r = (hi - lo) / 2
        out.append(c + (lo + hi) / 2 * s + (np.pi / 4 * r + np.mean(d @ n)) * n); radii.append(r)
    return np.array(out), float(np.median(radii))


# ---------- depth-jump split ----------
def split(depth, box, seed):
    """box, seed = (H,W) masks. -> the box pixels joined to the seed pixels through neighbours whose depth differs by less than JUMP."""
    ids, pairs = np.arange(depth.size).reshape(depth.shape), []
    for a, b in (((slice(None), slice(0, -1)), (slice(None), slice(1, None))), ((slice(0, -1), slice(None)), (slice(1, None), slice(None)))):
        ok = box[a] & box[b] & (np.abs(depth[a] - depth[b]) < JUMP)
        pairs.append(np.c_[ids[a][ok], ids[b][ok]])
    pairs = np.vstack(pairs)
    _, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(depth.size,) * 2), directed=False)
    return box & (lab.reshape(depth.shape) == np.bincount(lab[seed.ravel()]).argmax())


# ---------- pipeline ----------
def run(depth, K, spec):
    """depth (H,W) metres, K 3x3, spec dict (outer_d, thickness, max_height, max_width) -> (centerline (N,3), ring axes (N,3), rod radius, donut centre) in the camera frame."""
    outer_d, thickness = spec["outer_d"], spec["thickness"]
    X = backproject(depth, K).reshape(-1, 3)                                            # every pixel, so the split can work in the image
    P = X[depth.ravel() > 0]
    A, c, ux, uy, rad, top = find_donut(P[P[:, 2] < 2.0], outer_d / 2, thickness)
    floor_h = 0.008 * thickness / 0.02
    Q = (X - c) @ A.T
    lat, h = np.hypot(Q[:, 0] - ux, Q[:, 1] - uy), Q[:, 2]
    body = (lat < 1.1 * rad) & (h < top + floor_h)
    box = (depth.ravel() > 0) & (h > floor_h) & (h < top + spec["max_height"]) & (lat < spec["max_width"]) & ~body
    over = box & (lat < 0.5 * rad)
    if not over.any(): raise RuntimeError("no rod above the donut")
    seed = over & (h < np.percentile(h[over], 1) + 0.015)
    keep = split(depth, box.reshape(depth.shape), seed.reshape(depth.shape)).ravel()
    centerline, r = trace_rod(X[keep], Q[keep], ux, uy, rad, top, floor_h, body[keep], spec["max_height"], spec["max_width"])
    T = tangents(centerline)
    tail = centerline[-1] + np.arange(BIN, 0.75 * outer_d, BIN)[:, None] * T[-1]        # run past the tip so the ring comes off
    return np.vstack([centerline, tail]), np.vstack([T, np.tile(T[-1], (len(tail), 1))]), r, c + np.array([ux, uy, top / 2]) @ A


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder"); ap.add_argument("--spec", required=True, help="JSON: outer_d, thickness, max_height, max_width (m)"); ap.add_argument("-o", default="trajectory.csv")
    a = ap.parse_args()
    depth = np.load(os.path.join(a.folder, "ffs_depth_m.npy")).astype(np.float32); depth[~np.isfinite(depth)] = 0
    centres, axes, r, donut = run(depth, np.load(os.path.join(a.folder, "cam.npz"))["K_ir_left"], json.load(open(a.spec)))
    np.savetxt(a.o, np.c_[np.arange(len(centres)), centres, axes], "%g,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f", header="i,x,y,z,ax,ay,az", comments="")
    print(f"{len(centres)} poses -> {a.o}; rod radius {r * 1e3:.1f} mm")
