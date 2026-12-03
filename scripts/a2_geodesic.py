"""a2-geodesic: FFS depth + colour -> rod centerline -> ring poses (camera frame). The donut is found by its colour (yellow by default).

    python scripts/a2_geodesic.py data/recordings/d435/comp --outer-d 0.07 -o traj.csv

Input folder: ffs_depth_m.npy (metres, left-IR frame), cam.npz (K_ir_left, K_color, R_ir_to_color, t_ir_to_color), color_median.png. Needs numpy, scipy, opencv.
Output CSV: i,x,y,z,ax,ay,az = ring centre and ring axis (the rod tangent) in the camera frame (below), ~4 mm apart, ending past the rod tip.
Frame: the RealSense depth frame = optical frame of the LEFT infrared imager (metres, x right, y down, z forward, z along the optical axis). FFS disparity is relative to that image, so the output is in this frame.
To get colour-camera coordinates: X_color = R_ir_to_color @ X + t_ir_to_color (cam.npz), pixel = K_color projection of X_color.
"""
import argparse
import os

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

VOX, LINK, BIN = 0.003, 0.007, 0.004        # voxel size, max voxel link, arc-length step (m)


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


# ---------- donut from colour ----------
HSV_LO, HSV_HI = np.array([18, 100, 80]), np.array([36, 255, 255])      # donut colour range (OpenCV HSV): yellow


def find_donut(P, z, bgr):
    """P (H,W,3) camera-frame points, z (H,W) depth, bgr colour image in the depth pixels -> (A, c, ux, uy, radius, top, body (H,W) bool).
    The colour blob gives the donut pixels; the plate plane is fitted to the valid pixels around it; the donut is the circle enclosing the blob in plane coordinates."""
    ok = z > 0
    mask = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), HSV_LO, HSV_HI) & ((ok & (z < 1.5)) * 255).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n == 1: raise RuntimeError("no donut-coloured pixels")
    blob = lab == 1 + stats[1:, 4].argmax()
    body = blob & (np.abs(z - np.median(z[blob])) < 0.05)                 # drop background that shares the colour
    ys, xs = np.nonzero(body)
    half = int(4 * np.ptp(xs) / 2)
    box = np.zeros_like(ok); box[max(int(ys.mean() - 0.6 * half), 0):int(ys.mean() + 0.6 * half), max(int(xs.mean() - half), 0):int(xs.mean() + half)] = True
    near_plate = box & ok & ~body & (np.abs(z - np.median(P[body][:, 2])) < 0.08)
    n, c = ransac_plane(P[near_plate][::3], iters=600)
    A = plane_frame(n, c)
    q = (P[body] - c) @ A.T
    (ux, uy), rad = cv2.minEnclosingCircle(q[:, :2].astype(np.float32))
    return A, c, ux, uy, float(rad), float(np.percentile(q[:, 2], 95)), body


# ---------- rod: points connected to the donut, ordered by distance along the surface ----------
def tangents(C, k=3):
    T = np.array([C[min(i + k, len(C) - 1)] - C[max(i - k, 0)] for i in range(len(C))])
    return T / np.linalg.norm(T, axis=1, keepdims=True)


def trace_rod(X, Q, ux, uy, rad, top, floor_h, body):
    """X = camera-frame points, Q = the same in plane coordinates, body = points belonging to the donut. Returns (centerline, rod radius)."""
    lat = np.hypot(Q[:, 0] - ux, Q[:, 1] - uy)
    sel = (Q[:, 2] > floor_h) & (Q[:, 2] < top + 0.5) & (lat < 0.5) & ~body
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
    over = np.hypot(qn[:, 0] - ux, qn[:, 1] - uy) < 0.5 * rad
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


# ---------- pipeline ----------
def run(depth, K, bgr, outer_d):
    """depth (H,W) metres, K 3x3, bgr image registered to the depth pixels -> (centerline (N,3), ring axes (N,3), rod radius, donut centre), camera frame."""
    P = backproject(depth, K)
    A, c, ux, uy, rad, top, body = find_donut(P, depth, bgr)
    ok = depth > 0
    X = P[ok]; Q = (X - c) @ A.T
    centerline, r = trace_rod(X, Q, ux, uy, rad, top, top + 0.005, body[ok])
    T = tangents(centerline)
    tail = centerline[-1] + np.arange(BIN, 0.75 * outer_d, BIN)[:, None] * T[-1]        # run past the tip so the ring comes off
    return np.vstack([centerline, tail]), np.vstack([T, np.tile(T[-1], (len(tail), 1))]), r, c + np.array([ux, uy, top / 2]) @ A


def register_colour(depth, K, cam, bgr):
    """Resample the colour image into the depth camera's pixels (thin objects can ghost on the D435)."""
    X = backproject(depth, K) @ cam["R_ir_to_color"].T + cam["t_ir_to_color"]; Kc, z = cam["K_color"], np.maximum(X[..., 2], 1e-6)
    return cv2.remap(bgr, (Kc[0, 0] * X[..., 0] / z + Kc[0, 2]).astype(np.float32), (Kc[1, 1] * X[..., 1] / z + Kc[1, 2]).astype(np.float32), cv2.INTER_LINEAR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder"); ap.add_argument("--outer-d", type=float, required=True, help="donut outer diameter (m)"); ap.add_argument("-o", default="trajectory.csv")
    a = ap.parse_args()
    cam = np.load(os.path.join(a.folder, "cam.npz")); K = cam["K_ir_left"]
    depth = np.load(os.path.join(a.folder, "ffs_depth_m.npy")).astype(np.float32); depth[~np.isfinite(depth)] = 0
    bgr = register_colour(depth, K, cam, cv2.imread(os.path.join(a.folder, "color_median.png")))
    centres, axes, r, donut = run(depth, K, bgr, a.outer_d)
    np.savetxt(a.o, np.c_[np.arange(len(centres)), centres, axes], "%g,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f", header="i,x,y,z,ax,ay,az", comments="")
    print(f"{len(centres)} poses -> {a.o}; rod radius {r * 1e3:.1f} mm")
