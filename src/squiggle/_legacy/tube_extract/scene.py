"""Frame container, table-plane fit, and cropping the depth image down to 'points that could be tube'."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Camera, Donut, unit


@dataclass
class Frame:
    """One RGB-D frame. depth_m is float32 metres with 0 = no measurement (RealSense convention)."""
    depth_m: np.ndarray
    camera: Camera
    color_bgr: np.ndarray | None = None

    @classmethod
    def from_files(cls, depth_png: str, camera: Camera, color_png: str | None = None, depth_scale: float = 0.001):
        """Load a 16-bit depth PNG (millimetres by default, as saved from a RealSense) and an optional colour image."""
        raw = cv2.imread(depth_png, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(depth_png)
        color = cv2.imread(color_png) if color_png else None
        return cls(raw.astype(np.float32) * depth_scale, camera, color)


def fuse_depth_frames(frames, min_fraction: float = 0.3) -> np.ndarray:
    """Per-pixel median over several depth frames of a static scene, using only frames where the pixel was measured.
    Pixels measured in fewer than `min_fraction` of the frames stay invalid (0). Needs a fixed camera and scene."""
    stack = np.stack(frames).astype(np.float32)
    valid = stack > 0
    stack[~valid] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)       # all-NaN pixels are expected
        fused = np.nanmedian(stack, axis=0)
    fused[valid.sum(axis=0) < max(1.0, min_fraction * len(frames))] = 0
    return np.nan_to_num(fused).astype(np.float32)


@dataclass(frozen=True)
class Plane:
    """height(p) = normal . p + offset: distance above the plane, positive on the camera's side."""
    normal: np.ndarray
    offset: float

    def height(self, points: np.ndarray) -> np.ndarray:
        return points @ self.normal + self.offset


def fit_plane(frame: Frame, rng: np.random.Generator, iters: int = 150, inlier: float = 0.006, stride: int = 4) -> Plane:
    """Dominant plane (table or base plate) by RANSAC on a sub-sampled depth image, refined on its inliers."""
    pts = frame.camera.depth_to_points(frame.depth_m, stride=stride)
    if len(pts) > 6000:
        pts = pts[rng.choice(len(pts), 6000, replace=False)]
    tri = rng.integers(0, len(pts), (iters, 3))
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    normals = np.cross(b - a, c - a)
    length = np.linalg.norm(normals, axis=1)
    good = length > 1e-9
    normals[good] /= length[good, None]
    offsets = -(normals * a).sum(axis=1)
    votes = (np.abs(pts @ normals.T + offsets) < inlier).sum(axis=0)
    votes[~good] = 0
    best = votes.argmax()
    members = pts[np.abs(pts @ normals[best] + offsets[best]) < 1.5 * inlier]
    centre = members.mean(axis=0)
    normal = np.linalg.svd(members - centre, full_matrices=False)[2][2]
    offset = -normal @ centre
    if offset < 0:                      # make the camera (origin) be on the positive side
        normal, offset = -normal, -offset
    return Plane(normal, float(offset))


@dataclass
class SceneConfig:
    roi: float = 0.6              # only look at points within this distance of the donut (m)
    min_height: float = 0.010     # drop points closer than this to the plane: table, base plate, tube root (x donut.scale)
    donut_margin: float = 0.012   # drop points closer than this to the donut surface (donut pose may be off a bit) (x donut.scale)
    max_height: float = 2.0       # drop points higher above the plane than this (set from the known squiggle height) (m)
    tube_radius: float | None = None
    rod_height: float | None = None          # the rod's real height above the base plate (m), when known: the traced free end should reach it   # the tube's radius if known (m); methods that estimate it then use this instead


def tube_candidates(frame: Frame, donut: Donut, plane: Plane, cfg: SceneConfig) -> np.ndarray:
    """(N,3) points near the donut that are above the plane and not on the donut: tube plus whatever else is around."""
    box = frame.camera.window_around(donut.centre, cfg.roi)
    pts = frame.camera.depth_to_points(frame.depth_m, box)
    pts = pts[np.linalg.norm(pts - donut.centre, axis=1) < cfg.roi]
    height = plane.height(pts)
    pts = pts[(height > cfg.min_height * donut.scale) & (height < cfg.max_height)]
    return pts[donut.torus_distance(pts) > cfg.donut_margin * donut.scale]


def tube_start_points(donut: Donut, offset: float):
    """The two places just beyond the donut along its axis where tracing starts, with their directions."""
    return [(donut.centre + s * donut.axis * offset, s * donut.axis) for s in (+1.0, -1.0)]


def order_base_to_tip(path_a: np.ndarray, path_b: np.ndarray, plane: Plane):
    """Given the two traced halves (each starting at the donut), return (base_half, tip_half): the half whose far
    end is lower above the plane is the base."""
    ha, hb = plane.height(path_a[-1:])[0], plane.height(path_b[-1:])[0]
    return (path_a, path_b) if ha < hb else (path_b, path_a)
