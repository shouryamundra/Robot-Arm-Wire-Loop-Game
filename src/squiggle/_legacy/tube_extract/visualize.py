"""Overlay drawing for results: traced centerline, slide path, donut, and (if known) the true tube."""
from __future__ import annotations

import cv2
import numpy as np

from .estimates import SlidePlan, TubeEstimate
from .geometry import Camera, Donut


def _polyline(img, camera: Camera, points, colour, thickness=1):
    uv = camera.project(points).astype(int)
    for a, b in zip(uv[:-1], uv[1:]):
        cv2.line(img, tuple(int(x) for x in a), tuple(int(x) for x in b), colour, thickness)


def draw_result(color_bgr: np.ndarray, camera: Camera, tube: TubeEstimate, plan: SlidePlan | None, donut: Donut,
                truth: np.ndarray | None = None, scale: int = 2, crop: bool = False) -> np.ndarray:
    """Green = traced tube, yellow = true tube (if given), red dots = donut spine, cyan = planned donut centres,
    magenta ring = donut at the end of the plan. crop=True zooms to the region that was drawn and puts the summary
    text in a header strip instead of over the picture."""
    img = cv2.resize(color_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    cam = Camera(camera.fx * scale, camera.fy * scale, camera.cx * scale, camera.cy * scale, camera.width * scale, camera.height * scale)
    drawn = []                                                           # every point drawn, to find the region of interest
    if truth is not None:
        _polyline(img, cam, truth, (0, 255, 255), 2)
        drawn.append(cam.project(truth))
    if tube.ok:
        _polyline(img, cam, tube.centerline, (0, 220, 0), 2)
        drawn.append(cam.project(tube.centerline))
    ring = cam.project(donut.core_circle(60))
    drawn.append(ring)
    for p in ring.astype(int):
        cv2.circle(img, tuple(int(x) for x in p), 2, (0, 0, 255), -1)
    if plan is not None and len(plan.centres):
        for p in cam.project(plan.centres).astype(int):
            cv2.circle(img, tuple(int(x) for x in p), 2, (255, 255, 0), -1)
        end = cam.project(Donut(plan.centres[-1], plan.axes[-1], donut.scale).core_circle(60))
        drawn.append(end)
        for p in end.astype(int):
            cv2.circle(img, tuple(int(x) for x in p), 2, (255, 0, 255), -1)
    text = f"{tube.method}  tube radius {tube.radius * 1e3:.0f} mm  forward {len(tube.forward) * 4} mm"
    if plan is not None:
        text += f"  | {'FEASIBLE' if plan.feasible else 'BLOCKED: ' + plan.reason}  min clearance {plan.min_clearance * 1e3:.0f} mm"
    if not crop:
        cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return img
    pts = np.vstack(drawn)
    lo, hi = pts.min(axis=0) - 40, pts.max(axis=0) + 40
    centre, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, [240, 180])           # at least 480 x 360 around the action
    half[0], half[1] = max(half[0], half[1] * 4 / 3), max(half[1], half[0] * 3 / 4)   # keep a 4:3 shape
    x0, y0 = np.maximum((centre - half).astype(int), 0)
    x1, y1 = np.minimum((centre + half).astype(int), [img.shape[1], img.shape[0]])
    zoomed = cv2.resize(img[y0:y1, x0:x1], (720, int(720 * (y1 - y0) / max(x1 - x0, 1))), interpolation=cv2.INTER_AREA)
    header = np.zeros((30, zoomed.shape[1], 3), np.uint8)
    cv2.putText(header, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return np.vstack([header, zoomed])
