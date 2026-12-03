"""Depth preprocessing variants, to A/B test.

Every filter takes a list of depth frames of a STATIC scene (each (H,W) float32 metres, 0 = no measurement) and returns
one depth frame. Single-frame filters just use the first frame.

The `rs_*` filters are numpy imitations of librealsense's post-processing blocks (spatial, temporal, hole filling) so
they can be tried on synthetic data. The real blocks run on live frames; `capture_frames.py` records real scenes with
them switched on or off so the same comparison can be made on real data.
"""
from __future__ import annotations

from typing import Callable, Sequence

import cv2
import numpy as np

from .scene import fuse_depth_frames

DepthFilter = Callable[[Sequence[np.ndarray]], np.ndarray]


# ------------------------------------------------------------------ basic
def single(frames: Sequence[np.ndarray]) -> np.ndarray:
    """No fusion: the first frame."""
    return frames[0]


def median(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Per-pixel median of all frames where the pixel was measured (see scene.fuse_depth_frames)."""
    return fuse_depth_frames(frames)


# ------------------------------------------------------------------ librealsense-style blocks
def spatial(depth: np.ndarray, alpha: float = 0.5, delta: float = 0.02, iterations: int = 2) -> np.ndarray:
    """Edge-preserving smoothing like rs.spatial_filter: a recursive 1D filter run along rows and columns, forwards
    and backwards. A pixel is blended with its filtered neighbour only if both are valid and within `delta` metres."""
    d = depth.astype(np.float32).copy()

    def sweep(a: np.ndarray, reverse: bool) -> None:           # filters along axis 1 of `a`, in place
        idx = range(a.shape[1] - 2, -1, -1) if reverse else range(1, a.shape[1])
        step = 1 if reverse else -1
        for i in idx:
            cur, prev = a[:, i], a[:, i + step]
            blend = (cur > 0) & (prev > 0) & (np.abs(cur - prev) < delta)
            a[:, i] = np.where(blend, alpha * cur + (1 - alpha) * prev, cur)

    for _ in range(iterations):
        for transpose in (False, True):
            a = d.T if transpose else d
            sweep(a, reverse=False)
            sweep(a, reverse=True)
    return d


def temporal(frames: Sequence[np.ndarray], alpha: float = 0.4, delta: float = 0.02, persistence: int = 2,
             window: int = 8) -> np.ndarray:
    """Like rs.temporal_filter: running average over the frames where consecutive values agree within `delta`, and a
    pixel missing now keeps its last value if it was valid in at least `persistence` of the last `window` frames."""
    out = frames[0].astype(np.float32).copy()
    recent = [out > 0]
    for f in frames[1:]:
        valid, had = f > 0, out > 0
        agree = valid & had & (np.abs(f - out) < delta)
        new = np.where(agree, alpha * f + (1 - alpha) * out, np.where(valid, f, 0))
        keep = ~valid & had & (np.sum(recent[-window:], axis=0) >= persistence)
        new[keep] = out[keep]
        out = new.astype(np.float32)
        recent.append(valid)
    return out


def hole_fill(depth: np.ndarray, mode: str = "nearest", passes: int = 1) -> np.ndarray:
    """Like rs.hole_filling_filter: each missing pixel takes the nearest (smallest) or farthest (largest) valid depth in its
    3x3 neighbourhood. Beware: 'farthest' can paint the background over a thin tube."""
    d = depth.astype(np.float32).copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(passes):
        missing = d <= 0
        if mode == "farthest":
            fill = cv2.dilate(d, kernel)
        else:
            fill = cv2.erode(np.where(d > 0, d, 1e6).astype(np.float32), kernel)
            fill[fill >= 1e6] = 0
        d[missing] = fill[missing]
    return d


# ------------------------------------------------------------------ combinations (what gets registered)
def rs_spatial(frames: Sequence[np.ndarray]) -> np.ndarray:
    """RealSense spatial filter on the first frame only."""
    return spatial(frames[0])


def rs_temporal(frames: Sequence[np.ndarray]) -> np.ndarray:
    """RealSense temporal filter over all frames."""
    return temporal(frames)


def rs_chain(frames: Sequence[np.ndarray]) -> np.ndarray:
    """The usual live chain: spatial filter on every frame, temporal filter over the sequence, then hole filling."""
    return hole_fill(temporal([spatial(f) for f in frames]), mode="nearest")


def median_hole_fill(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Median fusion followed by hole filling (does filling help after fusion, or hurt thin tubes?)."""
    return hole_fill(median(frames), mode="nearest")


def median_spatial(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Median fusion followed by the edge-preserving spatial filter."""
    return spatial(median(frames))


FILTERS: dict[str, DepthFilter] = {
    "single": single,
    "median": median,
    "rs_spatial": rs_spatial,
    "rs_temporal": rs_temporal,
    "rs_chain": rs_chain,
    "median_holefill": median_hole_fill,
    "median_spatial": median_spatial,
}
