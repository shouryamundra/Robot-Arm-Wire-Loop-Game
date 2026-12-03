"""Fit the known rod (STL) to the traced path: the rod is rigid, flat, and stands on the plate, so only three numbers are unknown.

The STL is the half-scale base + rod (mm, z up from the plate's underside, plate top at z = 2.5 mm). Standing on the plate fixes its
height and tilt (the plate's plane), leaving the yaw about the plate normal and the position on the plate. The result replaces the
measured path (which carries a depth bias on a thin black rod) by the model's exact centreline, tip included.
"""
from __future__ import annotations

import os
import struct
from dataclasses import replace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import curves
from .estimates import TubeEstimate

# GROUND-TRUTH ONLY (oracle refiners "model"/"planar"): the competition does not provide the rod STL. Path patched for this repo layout.
STL = os.environ.get("SQUIGGLE_ROD_STL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "resources", "stl", "00_half_scale_original_base_rod.stl"))
PLATE_TOP = 2.5          # mm, from the STL
ROD_RADIUS = 5.0         # mm, from the STL


def _thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning: the one-pixel-wide middle line of a binary shape."""
    img = mask.astype(np.uint8).copy()
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1)
            P2, P3, P4, P5, P6, P7, P8, P9 = (p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2])
            nb = [P2, P3, P4, P5, P6, P7, P8, P9]
            B = sum(x.astype(int) for x in nb)
            A = sum(((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(int) for i in range(8))
            if step == 0:
                c = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                c = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            kill = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if kill.any():
                img[kill] = 0
                changed = True
    return img.astype(bool)


def load_centreline(path: str = STL, step: float = 2.0, res: float = 0.5) -> np.ndarray:
    """The rod's centreline from the base to the tip, in mm in the STL frame (x, 0, z), one point per `step` mm.
    The rod lies in the x-z plane, so its silhouette there is a band 10 mm wide: rasterise it and follow the middle of the band."""
    import cv2

    from .tube_rod import _geodesic
    d = open(path, "rb").read()
    n = struct.unpack("<I", d[80:84])[0]
    a = np.frombuffer(d[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count=n)
    tri = a["v"].reshape(-1, 3, 3).astype(float)
    tri = tri[tri[:, :, 2].min(axis=1) >= PLATE_TOP - 1e-3]                   # rod triangles: not the plate's
    x0, z1 = tri[:, :, 0].min() - 2, tri[:, :, 2].max() + 2
    w, h = int((tri[:, :, 0].max() + 2 - x0) / res), int((z1 - PLATE_TOP + 2) / res)
    mask = np.zeros((h, w), np.uint8)
    for t in tri:
        cv2.fillPoly(mask, [np.c_[(t[:, 0] - x0) / res, (z1 - t[:, 2]) / res].round().astype(np.int32)], 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    rows = np.nonzero(mask.any(axis=1))[0]
    base_row = rows.max()                                                     # the bottom of the silhouette: where the rod meets the plate
    start = (base_row, int(np.nonzero(mask[base_row])[0].mean()))
    skel = _thin(mask)                                                        # the middle line of the band
    ry, rx = np.nonzero(skel)
    s0 = int(np.argmin((ry - start[0]) ** 2 + (rx - start[1]) ** 2))
    top = rows.min()
    e0 = int(np.argmin((ry - top) ** 2 + (rx - np.nonzero(mask[top])[0].mean()) ** 2))
    ys, xs, _, pred = _geodesic(skel, (ry[s0], rx[s0]), np.ones(skel.shape))
    index = -np.ones(skel.shape, int)
    index[ys, xs] = np.arange(len(ys))
    k, chain = int(index[ry[e0], rx[e0]]), []
    while k >= 0:
        chain.append((ys[k], xs[k]))
        k = pred[k]
    px = np.array(chain[::-1])
    line = np.c_[x0 + px[:, 1] * res, np.zeros(len(px)), z1 - px[:, 0] * res]
    line[0] = [line[0, 0], 0.0, PLATE_TOP]
    tang = line[-1] - line[max(len(line) - 6, 0)]
    line = np.vstack([line, line[-1] + tang / np.linalg.norm(tang) * ROD_RADIUS])   # thinning stops one radius short of the flat end cap
    return curves.smooth(curves.resample(line, step), 0.3, step)


def _frame(plane_normal: np.ndarray):
    """(e1, e2, n) right-handed, n = the plate normal pointing up (the camera's side)."""
    n = plane_normal / np.linalg.norm(plane_normal)
    e1 = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


def place(model_mm: np.ndarray, yaw: float, shift: np.ndarray, plane, e1, e2, n) -> np.ndarray:
    """Model points (STL mm) -> camera frame (m): yaw about n, shifted along the plate, resting on the plate's top face."""
    x, y, z = model_mm[:, 0] * 1e-3, model_mm[:, 1] * 1e-3, (model_mm[:, 2] - PLATE_TOP) * 1e-3
    c, s = np.cos(yaw), np.sin(yaw)
    on_plate = shift[0] * e1 + shift[1] * e2 - plane.offset * n               # a point of the plate's plane (n.p = -offset), then the shift
    on_plate = on_plate - (on_plate @ n + plane.offset) * n
    return on_plate + (c * x - s * y)[:, None] * e1 + (s * x + c * y)[:, None] * e2 + z[:, None] * n


def _pixels(cam, P):
    return np.c_[P[:, 0] * cam.fx / P[:, 2] + cam.cx, P[:, 1] * cam.fy / P[:, 2] + cam.cy]


def fit_pose(model_mm: np.ndarray, data: np.ndarray, plane, cam, trim: float = 0.2):
    """Best (yaw, shift, rms_px) of the model for the measured path points `data`, fitted in the IMAGE: where the rod appears is accurate to
    about a pixel, while the depth of a thin black rod is biased by several mm, so the 3D distance to the trace would pull the pose off.
    The plate fixes the model's depth. Yaw by search, the shift on the plate by Gauss-Newton on the reprojection error."""
    e1, e2, n = _frame(plane.normal)
    data = data[plane.height(data) > 0.02]                                    # the rod above the ring and base region
    target = _pixels(cam, data)

    def solve(yaw, shift):
        for _ in range(8):
            M = place(model_mm, yaw, shift, plane, e1, e2, n)
            pm = _pixels(cam, M)
            dist, idx = cKDTree(pm).query(target)
            ok = dist <= np.quantile(dist, 1 - trim)
            Z, X, Y = M[idx[ok], 2], M[idx[ok], 0], M[idx[ok], 1]
            J = np.zeros((ok.sum(), 2, 2))
            for j, e in enumerate((e1, e2)):                                  # pixel motion for a unit shift along e1 / e2
                J[:, 0, j] = cam.fx / Z * e[0] - cam.fx * X / Z ** 2 * e[2]
                J[:, 1, j] = cam.fy / Z * e[1] - cam.fy * Y / Z ** 2 * e[2]
            r = (target[ok] - pm[idx[ok]]).reshape(-1)
            A = J.reshape(-1, 2)
            shift = shift + np.linalg.lstsq(A, r, rcond=None)[0]
        M = place(model_mm, yaw, shift, plane, e1, e2, n)
        dist = cKDTree(_pixels(cam, M)).query(target)[0]
        return float(np.sqrt((np.sort(dist)[: int(len(dist) * (1 - trim))] ** 2).mean())), shift

    c0 = data.mean(axis=0)
    best = None
    for yaw in np.deg2rad(np.arange(0, 360, 3.0)):
        m0 = place(model_mm, yaw, np.zeros(2), plane, e1, e2, n).mean(axis=0)
        sc, sh = solve(yaw, np.array([(c0 - m0) @ e1, (c0 - m0) @ e2]))
        if best is None or sc < best[0]:
            best = (sc, yaw, sh)
    for yaw in best[1] + np.deg2rad(np.arange(-3, 3.01, 0.5)):
        sc, sh = solve(yaw, best[2])
        if sc < best[0]:
            best = (sc, yaw, sh)
    return best[1], best[2], best[0]


_MODEL = None


def model_refiner(tube: TubeEstimate, frame, donut, plane) -> TubeEstimate:
    """Replace the measured path by the rod model fitted to it (start at the ring centre, up to the rod, then the exact centreline)."""
    global _MODEL
    if not tube.ok:
        return tube
    _MODEL = load_centreline() if _MODEL is None else _MODEL
    yaw, shift, rms = fit_pose(_MODEL, tube.forward, plane, frame.camera)
    e1, e2, n = _frame(plane.normal)
    M = place(_MODEL, yaw, shift, plane, e1, e2, n)
    h_ring = float(plane.height(donut.centre[None])[0])
    M = M[plane.height(M) >= h_ring - 1e-4]                                  # from the ring's height upward
    path = curves.resample(M, 0.004)                                           # starts ON the rod's axis at the ring's height: the ring is threaded on it
    return replace(tube, method=tube.method + "+model", centerline=path, donut_index=0, radius=ROD_RADIUS * 1e-3,
                   quality={**tube.quality, "model_fit_rms_px": round(rms, 1), "model_yaw_deg": round(float(np.degrees(yaw)) % 360, 1)})
