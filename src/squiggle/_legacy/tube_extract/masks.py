"""Tube masks for the silhouette methods when no segmenter (SAM) is available."""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import Donut
from .scene import Frame, Plane, SceneConfig, fit_plane, tube_candidates


def depth_mask(frame: Frame, donut: Donut, scene_cfg: SceneConfig | None = None, plane: Plane | None = None,
               rng: np.random.Generator | None = None) -> np.ndarray:
    """Boolean image of the pixels whose depth looks like tube: above the table plane, near the donut, not on the donut.
    Small holes are closed. Cheap, always available, but only as good as the depth (a tube without depth has no mask)."""
    cam = frame.camera
    plane = plane or fit_plane(frame, rng or np.random.default_rng(0))
    points = tube_candidates(frame, donut, plane, scene_cfg or SceneConfig())
    mask = np.zeros((cam.height, cam.width), np.uint8)
    if len(points):
        uv = np.rint(cam.project(points)).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        mask[uv[ok, 1], uv[ok, 0]] = 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask.astype(bool)
