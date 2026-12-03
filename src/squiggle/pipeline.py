"""An approach = locator | estimator | planner, all by registry name. `Approach.run(obs, spec)` -> Result."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import centerline, donut, trajectory  # noqa: F401  (register everything)
from .registry import ESTIMATORS, LOCATORS, PLANNERS
from .types import Centerline, DonutPose, ObjectSpec, Observation, Trajectory


@dataclass
class Result:
    approach: str
    donut: DonutPose | None
    centerline: Centerline | None
    trajectory: Trajectory | None
    ms: dict = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class Approach:
    name: str
    locator: str
    estimator: str
    planner: str = "ring"
    deployable: bool = True
    needs: str = ""                       # what the approach needs beyond depth: "colour" | "raw depth frames" | ""
    note: str = ""

    def run(self, obs: Observation, spec: ObjectSpec, plan: bool = True) -> Result:
        res, t0 = Result(self.name, None, None, None), time.perf_counter()
        try:
            res.donut = LOCATORS[self.locator](obs, spec); t1 = time.perf_counter()
            res.centerline = ESTIMATORS[self.estimator](obs, res.donut, spec); t2 = time.perf_counter()
            if plan: res.trajectory = PLANNERS[self.planner](res.centerline, res.donut, obs, spec)
            t3 = time.perf_counter(); res.ms = dict(locate=(t1 - t0) * 1e3, estimate=(t2 - t1) * 1e3, plan=(t3 - t2) * 1e3)
        except Exception as e:                                                               # a failing approach must not stop a benchmark
            res.error = f"{type(e).__name__}: {e}"
        return res
