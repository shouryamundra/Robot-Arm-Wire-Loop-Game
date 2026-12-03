"""Estimator 'slice' (approach 1): follow the rod upward from the donut, one 4 mm height slice at a time.
Candidates = valid, non-donut pixels above the donut top, near the donut. In each slice keep points within 2.5 cm of the PREDICTED position
(constant velocity), take the 2nd-98th percentile spread across the view ray for centre + radius, +pi/4*r along the ray (visible front half of a cylinder).
Assumes the rod only rises (one position per height), is greedy (no backtracking) and that anything near the prediction is rod."""
from __future__ import annotations

import numpy as np

from ..registry import ESTIMATORS
from ..types import Centerline, DonutPose, ObjectSpec, Observation


@ESTIMATORS.register("slice")
def slice_tracker(obs: Observation, donut: DonutPose, spec: ObjectSpec, bin_h: float = 0.004, max_h: float = 0.5) -> Centerline:
    fr = donut.frame; Q = fr.coords(obs.points()); ok = obs.valid; ux, uy = donut.xy; top = donut.top
    cam_pl = (-fr.c0) @ fr.A.T                                                              # camera position in plane coordinates
    rhat = np.array([ux - cam_pl[0], uy - cam_pl[1]]); rhat /= np.linalg.norm(rhat); shat = np.array([-rhat[1], rhat[0]])
    sel = ok & ~donut.body & (Q[..., 2] > top + 0.004) & (Q[..., 2] < top + max_h) & (np.hypot(Q[..., 0] - ux, Q[..., 1] - uy) < 0.5)
    idx = np.flatnonzero(sel.ravel()); Qs = Q.reshape(-1, 3)[idx]
    a_all, d_all = Qs[:, :2] @ shat, Qs[:, :2] @ rhat
    hb = np.floor((Qs[:, 2] - top - 0.004) / bin_h).astype(int)
    pts, rads, used = [], [], []
    pred, prev, miss = np.array([ux, uy]), None, 0
    for k in range(int(max_h / bin_h)):
        m = np.nonzero(hb == k)[0]
        near = m[np.hypot(Qs[m, 0] - pred[0], Qs[m, 1] - pred[1]) < 0.025]
        if len(near) >= 6:
            lo, hi = np.percentile(a_all[near], [2, 98]); mid = (lo + hi) / 2
            near = near[(np.abs(a_all[near] - mid) < (hi - lo) / 2 + 0.003) & (np.abs(d_all[near] - np.median(d_all[near])) < 0.02)]   # drop flying pixels
        if len(near) < 6:
            miss += 1
            if miss >= 5: break
            continue
        miss = 0
        lo, hi = np.percentile(a_all[near], [2, 98]); r = (hi - lo) / 2
        xy = (lo + hi) / 2 * shat + (d_all[near].mean() + 0.785 * r) * rhat                  # visible front surface -> axis: +pi/4 r along the view ray
        pts.append(np.r_[xy, Qs[near, 2].mean()]); rads.append(r); used.append(idx[near])
        pred = xy + (xy - prev) if prev is not None else xy; prev = xy
    if not used: return Centerline(np.zeros((0, 3)), meta=dict(failed="no slice had >= 6 points"))
    rod = np.zeros(obs.depth_m.shape, bool); rod.ravel()[np.concatenate(used)] = True
    return Centerline(fr.to_camera(np.array(pts)), np.array(rads), dict(slices=len(pts)), rod)
