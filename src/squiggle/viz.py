"""Overlays: rod pixels (magenta), donut body (green), centreline (white dots), donut start (red circle), drawn on the depth camera's own image
(left IR on the D435; colour = left imager on the D405) so nothing is displaced by a colour warp."""
from __future__ import annotations

import cv2
import numpy as np

from .pipeline import Result
from .types import Observation


def draw_overlay(obs: Observation, res: Result, path: str, truth: np.ndarray | None = None) -> None:
    ir = obs.ir_left
    im = (cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR) if (obs.meta.get("camera", "").lower().find("d435") >= 0 and ir is not None) else
          (obs.color_bgr if obs.color_bgr is not None else (cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR) if ir is not None else np.zeros((*obs.depth_m.shape, 3), np.uint8)))).copy()
    c, d = res.centerline, res.donut
    if c is not None and c.rod_mask is not None: im[c.rod_mask] = (0.55 * im[c.rod_mask] + 0.45 * np.array([255, 0, 255])).astype(np.uint8)
    if d is not None: im[d.body] = (0.5 * im[d.body] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    if truth is not None:
        for q in obs.camera.project(truth): cv2.circle(im, tuple(int(x) for x in q), 1, (0, 255, 0), -1)
    pts = [obs.camera.project(c.points)] if c is not None and len(c.points) else []
    if pts:
        for q in pts[0]: cv2.circle(im, tuple(int(x) for x in q), 2, (255, 255, 255), -1)
    if d is not None: cv2.circle(im, tuple(int(x) for x in obs.camera.project(d.start[None])[0]), 6, (0, 0, 255), 2)
    if pts:
        u = pts[0]; x0, x1 = int(u[:, 0].min() - 120), int(u[:, 0].max() + 120); y0 = int(u[:, 1].min() - 60); y1 = int(obs.camera.project(d.start[None])[0][1] + 80) if d is not None else int(u[:, 1].max() + 60)
        im = im[max(y0, 0):y1, max(x0, 0):x1]
    cv2.imwrite(path, cv2.resize(im, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_NEAREST))
