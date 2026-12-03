"""Locator 'colour': the donut is the yellow blob. Colour -> base plane (RANSAC around it) -> donut circle in plane coordinates."""
from __future__ import annotations

import cv2
import numpy as np

from ..frames import frame_toward_camera, ransac_plane
from ..registry import LOCATORS
from ..types import DonutPose, ObjectSpec, Observation


def yellow_mask(rgb, near, hsv):
    m = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV), hsv[0], hsv[1]) & (near.astype(np.uint8) * 255)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return lab == 1 + np.argmax(st[1:, 4]) if n > 1 else m > 0


@LOCATORS.register("colour")
def colour(obs: Observation, spec: ObjectSpec) -> DonutPose:
    z, P = obs.depth_m, obs.points(); ok = z > 0; H, W = z.shape
    ym = yellow_mask(obs.color_bgr, ok & (z < 1.5), spec.colour_hsv) & ok
    ys, xs = np.nonzero(ym); yz = z[ym]
    keep = np.abs(yz - np.median(yz)) < 0.05
    body = np.zeros_like(ym); body[ys[keep], xs[keep]] = True
    cd = np.median(P[body], 0)
    # base plane: valid non-yellow pixels around the donut, within +-8 cm of its depth
    cy, cx = ys[keep].mean(), xs[keep].mean(); r3 = int(4 * (np.ptp(xs[keep]) / 2))
    box = np.zeros_like(ok); box[int(max(cy - r3 * .6, 0)):int(min(cy + r3 * .6, H)), int(max(cx - r3, 0)):int(min(cx + r3, W))] = True
    cand = box & ok & ~body & (np.abs(z - cd[2]) < 0.08)
    n, c0 = ransac_plane(P[cand][::3]); frame = frame_toward_camera(n, c0)
    q = frame.coords(P[body])
    (ux, uy), rad = cv2.minEnclosingCircle(q[:, :2].astype(np.float32))
    return DonutPose("colour", frame, np.array([ux, uy]), float(rad), float(np.percentile(q[:, 2], 95)), body)
