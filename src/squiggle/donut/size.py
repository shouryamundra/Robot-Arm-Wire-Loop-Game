"""Locator 'size': NO colour. The donut is found from its size and shape only.
1. candidate planes (sequential RANSAC: the base plane is not always the biggest plane)
2. on each plane, raster the points just above it and template-match a disc of the donut's outer radius that is isolated (empty ring outside),
   has a flat top at donut height, and has the base plane visible around it
3. best (plane, disc) over all planes.
All lengths are scaled from the ObjectSpec, relative to the tape roll the constants were first written for (R 3.5 cm, 2 cm tall)."""
from __future__ import annotations

import cv2
import numpy as np

from ..frames import plane_candidates
from ..registry import LOCATORS
from ..types import DonutPose, ObjectSpec, Observation


def _kern(r0, r1, cell):
    k = int(np.ceil(r1 / cell)); yy, xx = np.mgrid[-k:k + 1, -k:k + 1]; rr = np.hypot(xx, yy) * cell
    m = ((rr >= r0) & (rr <= r1)).astype(np.float32); return m / m.sum()


def donuts_on_plane(Q, ok, spec: ObjectSpec, peaks: int = 6):
    sR, sH = spec.donut_outer_r / 0.035, spec.donut_thickness / 0.02          # radial scale, height scale (tape roll = 1)
    cell = 0.003 * sR; R_RANGE = (0.026 * sR, 0.044 * sR); TOP_RANGE = (0.012 * sH, 0.030 * sH); lo, hi = 0.008 * sH, 0.035 * sH
    h = Q[..., 2]; box = ok & (np.abs(Q[..., 0]) < 0.8) & (np.abs(Q[..., 1]) < 0.8); S = int(1.6 / cell) + 1

    def raster(m):
        ij = np.floor((Q[m][:, :2] + 0.8) / cell).astype(int); r = np.zeros((S, S), np.float32); r[ij[:, 1], ij[:, 0]] = 1; return r
    ras = raster(box & (h > lo) & (h < hi)); q = Q[box & (h > lo) & (h < hi)]
    floor = raster(box & (np.abs(h) < 0.004))
    f2 = lambda im, k: cv2.filter2D(im, -1, k, borderType=cv2.BORDER_CONSTANT)
    sc_best = np.full((S, S), -9, np.float32); R_best = np.zeros((S, S), np.float32)
    for R in np.arange(R_RANGE[0], R_RANGE[1] + 1e-6, cell):
        fill, out = f2(ras, _kern(0, R, cell)), f2(ras, _kern(R, R + 0.012 * sR, cell)); sc = fill - out; sc[fill < 0.25] = -9
        up = sc > sc_best; sc_best[up] = sc[up]; R_best[up] = R
    res = []; sup = int(round(25 * 0.003 / cell))
    for _ in range(peaks):
        y, x = np.unravel_index(sc_best.argmax(), sc_best.shape)
        if sc_best[y, x] <= 0: break
        R = float(R_best[y, x]); ux, uy = x * cell - 0.8 + cell / 2, y * cell - 0.8 + cell / 2
        sc_best[max(y - sup, 0):y + sup + 1, max(x - sup, 0):x + sup + 1] = -9
        ins = np.hypot(q[:, 0] - ux, q[:, 1] - uy) < R; hh = q[ins, 2]
        if len(hh) < 50: continue
        hist, e = np.histogram(hh, bins=np.arange(lo, hi + 1e-4, 0.002 * sH)); top = e[hist.argmax()] + 0.001 * sH
        base = float(f2(floor, _kern(R + 0.01 * sR, R + 0.05 * sR, cell))[y, x])
        d = dict(ux=ux, uy=uy, rad=R, top=float(np.median(hh[np.abs(hh - top) < 0.003 * sH])), flat=float(hist.max() / len(hh)), base=base)
        d["match"] = float(f2(ras, _kern(0, R, cell))[y, x] - f2(ras, _kern(R, R + 0.012 * sR, cell))[y, x])
        d["ok"] = TOP_RANGE[0] <= d["top"] <= TOP_RANGE[1] and d["flat"] > 0.12 and base > 0.3
        d["score"] = d["match"] * d["flat"] * base if d["ok"] else 0
        res.append(d)
    return res


@LOCATORS.register("size")
def size(obs: Observation, spec: ObjectSpec) -> DonutPose:
    P, ok = obs.points(), obs.valid; best, n_cand = None, 0
    for frame, cnt in plane_candidates(P, ok):
        Q = frame.coords(P)
        for d in donuts_on_plane(Q, ok, spec):
            n_cand += 1; d.update(frame=frame, Q=Q)
            if d["score"] > (best["score"] if best else 0): best = d
    if best is None: raise RuntimeError("no donut-sized flat ring found on any plane")
    Q = best["Q"]; sH = spec.donut_thickness / 0.02
    body = (np.hypot(Q[..., 0] - best["ux"], Q[..., 1] - best["uy"]) < 1.1 * best["rad"]) & (Q[..., 2] < best["top"] + 0.008 * sH) & ok
    return DonutPose("size", best["frame"], np.array([best["ux"], best["uy"]]), best["rad"], best["top"], body,
                     dict(match=best["match"], flat=best["flat"], base=best["base"], candidates=n_cand))
