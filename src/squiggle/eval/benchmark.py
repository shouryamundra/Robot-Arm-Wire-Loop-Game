"""Benchmarks. `real`: every approach on every recording (no truth: agreement, straightness, trajectory feasibility, time). `synth`: every approach on rendered shapes with exact truth."""
from __future__ import annotations

import csv
import os
import time

import numpy as np

from ..approaches import APPROACHES, deployable
from ..io import list_recordings, load_recording
from ..pipeline import Approach
from ..types import ObjectSpec
from .metrics import centerline_error, consensus_error, straightness


def _md(rows: list[dict], cols: list[str]) -> str:
    f = lambda v: "" if v is None else (f"{v:.1f}" if isinstance(v, float) else str(v))
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(f(r.get(c)) for c in cols) + " |" for r in rows]; return "\n".join(out)


def bench_real(names: list[str] | None = None, source: str = "ffs", out_dir: str = "outputs/bench", recordings: list[str] | None = None, spec: ObjectSpec | None = None) -> str:
    names = names or deployable(); spec = spec or ObjectSpec.lab_tape_roll(); rows = []
    for rec in recordings or list_recordings():
        if source == "ffs" and not os.path.exists(os.path.join(rec, "ffs_depth_m.npy")): continue
        obs = load_recording(rec, source, frames=True); ests = {}; part = []
        for n in names:
            r = APPROACHES[n].run(obs, spec); c = r.centerline
            row = dict(recording=obs.meta["name"], approach=n, error=r.error, bins=None if c is None else len(c.points), length_cm=None if c is None else c.length * 100,
                       feasible=None if r.trajectory is None else r.trajectory.feasible, min_clear_mm=None if r.trajectory is None else r.trajectory.min_clearance * 1000,
                       ms=sum(r.ms.values()) if r.ms else None)
            if c is not None and c.ok:
                ests[n] = c.points
                if rec.rstrip("/").endswith("line"): row.update(line_rms_mm=straightness(c.points)["rms"])
            part.append(row)
        cons = consensus_error(ests)
        for row in part: row["consensus_mm"] = cons.get(row["approach"])
        rows += part
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"real_{source}.csv"), "w", newline="") as f:
        cols = ["recording", "approach", "error", "bins", "length_cm", "feasible", "min_clear_mm", "ms", "line_rms_mm", "consensus_mm"]
        w = csv.DictWriter(f, cols); w.writeheader(); [w.writerow({k: r.get(k) for k in cols}) for r in rows]
    md = f"# Real recordings, depth source `{source}`, spec `{spec.name}` ({time.strftime('%Y-%m-%d %H:%M')})\n\nNo ground truth. `consensus_mm` = distance to the median of the other approaches (agreement, not accuracy). `line_rms_mm` = straightness on the straight rod.\n\n" + _md(rows, cols)
    open(os.path.join(out_dir, f"real_{source}.md"), "w").write(md + "\n"); return md


def bench_synth(names: list[str] | None = None, shapes: list[str] | None = None, out_dir: str = "outputs/bench") -> str:
    from ..sim import make_observation, shape_names
    names = names or deployable(); spec = ObjectSpec.lab_tape_roll(); rows = []
    for sh in shapes or shape_names():
        obs, truth = make_observation(sh)
        for n in names:
            a = APPROACHES[n]
            if a.locator == "colour": a = Approach(a.name, "given", a.estimator, a.planner, a.deployable, a.needs, a.note)    # no colour in the render: give the true donut
            r = a.run(obs, spec); c = r.centerline
            row = dict(shape=sh, approach=n, error=r.error)
            if c is not None and len(c.points) > 1: row.update(centerline_error(c.points, truth["path_camera"]))
            row["feasible"] = None if r.trajectory is None else r.trajectory.feasible
            rows.append(row)
    os.makedirs(out_dir, exist_ok=True)
    cols = ["shape", "approach", "error", "mean", "p95", "max", "coverage", "length_ratio", "feasible"]
    with open(os.path.join(out_dir, "synth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); [w.writerow({k: r.get(k) for k in cols}) for r in rows]
    md = (f"# Synthetic scenes with exact truth ({time.strftime('%Y-%m-%d %H:%M')})\n\nmean/p95/max = mm distance of the estimate to the true path; coverage = share of the true path within 5 mm of the estimate; "
          "colour approaches get the true donut (no colour in a render).\n\n" + _md(rows, cols))
    open(os.path.join(out_dir, "synth.md"), "w").write(md + "\n"); return md


def bench_truth(names: list[str] | None = None, source: str = "ffs", out_dir: str = "outputs/bench", min_visible: float = 0.85) -> str:
    """Score against the rod STL (ground truth, scoring only) on recordings where the STL registers well (only the competition-like `comp` rod has an STL)."""
    from .stl_truth import register
    names = names or deployable(); spec = ObjectSpec.lab_tape_roll(); rows = []; skipped = []
    for rec in list_recordings():
        if source == "ffs" and not os.path.exists(os.path.join(rec, "ffs_depth_m.npy")): continue
        obs = load_recording(rec, source, frames=True)
        try:
            donut = APPROACHES["a2-geodesic"].run(obs, spec, plan=False).donut; truth, q = register(obs, donut)
        except Exception as e:
            skipped.append(f"{obs.meta['name']}: {e}"); continue
        if q["stl_visible_fraction"] < min_visible: skipped.append(f"{obs.meta['name']}: STL does not match this rod (visible {q['stl_visible_fraction']:.2f})"); continue
        for n in names:
            r = APPROACHES[n].run(obs, spec, plan=False); c = r.centerline
            row = dict(recording=obs.meta["name"], approach=n, error=r.error, stl_visible=q["stl_visible_fraction"], stl_inlier_mm=q["inlier_median_mm"])
            if c is not None and len(c.points) > 1: row.update(centerline_error(c.points, truth))
            rows.append(row)
    cols = ["recording", "approach", "error", "mean", "p95", "max", "coverage", "length_ratio", "stl_visible", "stl_inlier_mm"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "truth_stl.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); [w.writerow({k: r.get(k) for k in cols}) for r in rows]
    md = (f"# Scored against the rod STL ({time.strftime('%Y-%m-%d %H:%M')})\n\nSTL = ground truth for scoring ONLY. mean/p95/max in mm; coverage = share of the STL path within 5 mm of the estimate. "
          "Only the competition-like `comp` rod has an STL; recordings where it does not register are skipped:\n\n" + "\n".join(f"- {s}" for s in skipped) + "\n\n" + _md(rows, cols))
    open(os.path.join(out_dir, "truth_stl.md"), "w").write(md + "\n"); return md
