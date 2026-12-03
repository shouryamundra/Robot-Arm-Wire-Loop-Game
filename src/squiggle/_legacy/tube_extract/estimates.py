"""Result containers shared by both methods and the planner."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TubeEstimate:
    """The tube as seen by one method.

    centerline   (N,3) camera-frame points, ~4 mm apart, ordered base -> free end
    donut_index  index of the centerline point nearest the donut; centerline[donut_index:] is the stretch to slide along
    radius       tube radius in metres
    base_reached the trace found the table / base plate in one direction (so the other direction is the free end)
    quality      method specific numbers to judge how much to trust the result (e.g. fraction of steps with data)
    timings_ms   time per stage
    """
    method: str
    centerline: np.ndarray
    donut_index: int
    radius: float
    base_reached: bool
    quality: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)

    @property
    def forward(self) -> np.ndarray:
        return self.centerline[self.donut_index:]

    @property
    def ok(self) -> bool:
        return len(self.forward) >= 4


@dataclass
class SlidePlan:
    """Donut poses that slide it along the tube past the free end."""
    centres: np.ndarray        # (M,3)
    axes: np.ndarray           # (M,3) unit
    clearance: np.ndarray      # (M,) metres between donut surface and tube surface (negative = collision)
    feasible: bool
    reason: str
    plan_ms: float

    @property
    def min_clearance(self) -> float:
        return float(self.clearance.min()) if len(self.clearance) else -1.0
