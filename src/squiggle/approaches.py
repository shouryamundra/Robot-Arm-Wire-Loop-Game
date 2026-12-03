"""The catalogue of approaches (name -> locator | estimator | planner). Add one line to add an approach."""
from __future__ import annotations

from .pipeline import Approach

APPROACHES: dict[str, Approach] = {}


def _add(a: Approach):
    APPROACHES[a.name] = a


# --- geometry on the depth point cloud (this repo's new code) ---
_add(Approach("a1-slice", "colour", "slice", note="approach 1: colour donut + greedy height-slice tracker (rod must rise)", needs="colour"))
_add(Approach("a2-geodesic", "colour", "geodesic", note="approach 2: colour donut + voxel graph, geodesic bins", needs="colour"))
_add(Approach("a3-colourfree", "size", "geodesic_wide", note="approach 3: donut by size/shape only + voxel graph"))
_add(Approach("a4-size-slice", "size", "slice", note="colour-free donut + slice tracker (new combination)"))
# --- legacy depth-frame pipelines (ring_on_tube), donut pose from the colour locator, depth frames as given ---
for _spec in ["trace.median", "global.median", "global.median+polish", "global.median+jointd", "global.median+polish+jointd",
              "rod.median", "rod.median+polish", "rod.single", "silhouette.median", "select.median+joint"]:
    _add(Approach("L-" + _spec, "colour", "legacy:" + _spec, note=f"legacy ring_on_tube pipeline {_spec}", needs="colour"))
# colour-free variants of the best legacy ones
_add(Approach("L-rod.median@size", "size", "legacy:rod.median", note="legacy rod.median with the colour-free donut locator"))
_add(Approach("L-global.median+jointd@size", "size", "legacy:global.median+jointd", note="legacy global+jointd with the colour-free donut locator"))
# --- ORACLES: use the rod STL, not deployable ---
for _spec in ["rod.median+model", "rod.median+planar"]:
    _add(Approach("ORACLE-" + _spec, "colour", f"legacy:{_spec}!oracle", deployable=False, note="uses the rod STL / flatness: scoring reference only", needs="colour"))


def deployable() -> list[str]:
    return [n for n, a in APPROACHES.items() if a.deployable]
