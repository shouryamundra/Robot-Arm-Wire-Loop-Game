"""Tiny named registries: every plug-in kind (donut locator, centerline estimator, trajectory planner) registers factories by name."""
from __future__ import annotations


class Registry(dict):
    def __init__(self, kind: str):
        super().__init__(); self.kind = kind

    def register(self, name: str):
        def deco(obj):
            if name in self: raise KeyError(f"{self.kind} {name!r} already registered")
            self[name] = obj; return obj
        return deco

    def build(self, name: str, **kw):
        if name not in self: raise KeyError(f"unknown {self.kind} {name!r}; have {sorted(self)}")
        return self[name](**kw)


LOCATORS = Registry("donut locator")        # (obs, spec) -> DonutPose
ESTIMATORS = Registry("centerline estimator")   # (obs, donut, spec) -> Centerline
PLANNERS = Registry("trajectory planner")   # (centerline, donut, obs, spec) -> Trajectory
