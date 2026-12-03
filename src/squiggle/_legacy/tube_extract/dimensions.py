"""What is known about the squiggle beforehand (its largest size), used to prune clutter and to sanity-check results.

The donut's size is fixed (geometry.py). For the squiggle we are only told its maximum height and width, and
optionally a tube diameter range. We never get its shape.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimates import TubeEstimate
from .scene import Plane, SceneConfig


@dataclass(frozen=True)
class Dimensions:
    max_height: float                                # largest height above the base plate / table (m)
    max_width: float                                 # largest horizontal extent of the squiggle (m)
    tube_diameter: tuple[float, float] | None = None  # (min, max) tube diameter in metres, if known
    plate_thickness: float = 0.0025                  # base plate thickness (m): max_height is measured from its underside (STL: 2.5 mm)

    def scene_config(self, margin: float = 0.04) -> SceneConfig:
        """Look only where the squiggle can be: within its bounding size of the donut, and below its maximum height."""
        return SceneConfig(roi=float(np.hypot(self.max_height, self.max_width)) + margin,
                           max_height=self.max_height + margin,
                           tube_radius=sum(self.tube_diameter) / 4 if self.tube_diameter else None,
                           rod_height=self.max_height - self.plate_thickness)      # the rod's free end, above the plate's top face

    def check(self, tube: TubeEstimate, plane: Plane, margin: float = 0.04) -> dict:
        """Does the stretch we plan along (donut to free end) fit inside the known size? Returns booleans and the
        measured values. An estimate that does not fit is suspect (it followed clutter, or ran off the end). The part
        behind the donut is ignored: it does not affect the plan and tends to wander."""
        pts = tube.forward
        height = float(plane.height(pts).max())
        flat = pts - np.outer(plane.height(pts), plane.normal)               # projected onto the plane
        centred = flat - flat.mean(axis=0)
        span = float(np.ptp(centred @ np.linalg.svd(centred, full_matrices=False)[2][0])) if len(pts) > 2 else 0.0
        out = dict(height_m=height, width_m=span, fits_height=height <= self.max_height + margin,
                   fits_width=span <= self.max_width + margin)
        if self.tube_diameter:
            out["fits_diameter"] = bool(self.tube_diameter[0] - 0.003 <= 2 * tube.radius <= self.tube_diameter[1] + 0.003)
        out["fits"] = all(v for k, v in out.items() if k.startswith("fits_"))
        return out
