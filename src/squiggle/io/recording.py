"""Load a recorded scene (data/recordings/<camera>/<rod>/) into an Observation.

Directory content (written by scripts/collect.py): cam.npz (K_ir_left, K_color, R_ir_to_color, t_ir_to_color, depth_scale),
depth_NNN.png (30 frames, depth camera frame), *_median.png, color_median.png, ir_left_median.png, ir_right_median.png,
ffs_depth_m.npy (Fast-FoundationStereo depth, optional), info.json.
"""
from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np

from ..types import Camera, Observation

DATA_ROOT = os.path.abspath(os.environ.get("SQUIGGLE_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))


def list_recordings(root: str | None = None) -> list[str]:
    """All recording directories (those with a cam.npz) under data/recordings and data/recordings_side."""
    root = root or DATA_ROOT
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, "recordings*", "*", "*", "cam.npz")))


def load_recording(path: str, source: str = "ffs", frames: bool = False) -> Observation:
    """source: 'ffs' (Fast-FoundationStereo depth) or 'camera' (median of the camera's own 30 depth frames). frames=True also loads the 30 raw frames."""
    c = np.load(os.path.join(path, "cam.npz"))
    scale = float(c["depth_scale"])
    if source == "ffs":
        z = np.load(os.path.join(path, "ffs_depth_m.npy")).astype(np.float32)
    elif source == "camera":
        z = cv2.imread(os.path.join(path, "depth_median.png"), -1).astype(np.float32) * scale
    else:
        raise ValueError(source)
    z[~np.isfinite(z)] = 0
    H, W = z.shape; cam = Camera.from_K(c["K_ir_left"], W, H)
    # colour registered into the depth frame (the D405's colour already is the left imager; on the D435 thin objects ghost)
    P = cam.points(z); Pc = P @ c["R_ir_to_color"].T + c["t_ir_to_color"]; zc = np.maximum(Pc[..., 2], 1e-6); Kc = c["K_color"]
    col = cv2.imread(os.path.join(path, "color_median.png"))
    rgb = cv2.remap(col, (Kc[0, 0] * Pc[..., 0] / zc + Kc[0, 2]).astype(np.float32), (Kc[1, 1] * Pc[..., 1] / zc + Kc[1, 2]).astype(np.float32), cv2.INTER_LINEAR)
    ir = cv2.imread(os.path.join(path, "ir_left_median.png"), 0)
    info = json.load(open(os.path.join(path, "info.json"))) if os.path.exists(os.path.join(path, "info.json")) else {}
    fr = None
    if frames:
        fr = [cv2.imread(f, -1).astype(np.float32) * scale for f in sorted(glob.glob(os.path.join(path, "depth_[0-9]*.png")))]
        if source == "ffs": fr = [z]            # FFS gives one fused depth: nothing to fuse
    parts = os.path.normpath(path).split(os.sep)
    return Observation(cam, z, fr or None, rgb, ir, dict(path=path, camera=info.get("camera", parts[-2]), name="/".join(parts[-2:]), source=source, baseline_m=info.get("baseline_m")))
