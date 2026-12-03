"""squiggle list | run REC APPROACH | bench real|synth|truth | truth REC APPROACH | export REC APPROACH"""
from __future__ import annotations

import argparse
import os


def main(argv=None):
    ap = argparse.ArgumentParser(prog="squiggle"); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="approaches and recordings")
    r = sub.add_parser("run", help="run one approach on one recording"); r.add_argument("recording"); r.add_argument("approach")
    r.add_argument("--source", default="ffs", choices=["ffs", "camera"]); r.add_argument("--out", default="outputs/run"); r.add_argument("--spec", default="lab_tape_roll", help="preset name or a JSON file (see specs/)")
    b = sub.add_parser("bench", help="benchmark"); b.add_argument("kind", choices=["real", "synth", "truth"]); b.add_argument("--source", default="ffs"); b.add_argument("--all", action="store_true", help="include oracle approaches")
    b.add_argument("--approaches", nargs="*"); b.add_argument("--shapes", nargs="*")
    t = sub.add_parser("truth", help="score an approach against the rod STL (ground truth, scoring only)"); t.add_argument("recording"); t.add_argument("approach", nargs="*")
    a = ap.parse_args(argv)
    from . import APPROACHES, ObjectSpec, list_recordings, load_recording, deployable
    from .eval import benchmark as bm
    spec_of = lambda n: ObjectSpec.from_file(n) if n.endswith(".json") else getattr(ObjectSpec, n)()
    if a.cmd == "list":
        print("approaches:"); [print(f"  {n:34s} {'' if x.deployable else '[ORACLE] '}{x.locator} | {x.estimator} | {x.planner}   {x.note}") for n, x in APPROACHES.items()]
        print("recordings:"); [print("  " + p) for p in list_recordings()]
    elif a.cmd == "run":
        from .viz import draw_overlay
        from .trajectory import trajectory_to_csv
        obs = load_recording(a.recording, a.source, frames=True); res = APPROACHES[a.approach].run(obs, spec_of(a.spec))
        if res.error: raise SystemExit(res.error)
        os.makedirs(a.out, exist_ok=True); base = os.path.join(a.out, f"{obs.meta['name'].replace('/', '_')}_{a.approach}")
        draw_overlay(obs, res, base + ".png"); trajectory_to_csv(res.trajectory, base + "_trajectory.csv")
        import numpy as np; np.savez(base + ".npz", centreline=res.centerline.points, radius=res.centerline.radius, start=res.donut.start, up=res.donut.axis, traj_centres=res.trajectory.centres, traj_axes=res.trajectory.axes)
        print(f"{a.approach}: bins={len(res.centerline.points)} length={res.centerline.length*100:.1f}cm feasible={res.trajectory.feasible} min_clear={res.trajectory.min_clearance*1000:.1f}mm  -> {base}.*")
    elif a.cmd == "bench":
        names = a.approaches or (list(APPROACHES) if a.all else deployable())
        print({"real": lambda: bm.bench_real(names, a.source), "synth": lambda: bm.bench_synth(names, a.shapes), "truth": lambda: bm.bench_truth(names, a.source)}[a.kind]())
    elif a.cmd == "truth":
        from .eval.stl_truth import register
        from .eval.metrics import centerline_error
        obs = load_recording(a.recording, "ffs", frames=True); spec = ObjectSpec.lab_tape_roll()
        donut = APPROACHES["a2-geodesic"].run(obs, spec, plan=False).donut
        truth, q = register(obs, donut); print("STL registered:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in q.items()})
        for n in (a.approach or deployable()):
            res = APPROACHES[n].run(obs, spec, plan=False)
            if res.centerline is not None and res.centerline.ok: print(f"  {n:34s}", {k: round(v, 3) for k, v in centerline_error(res.centerline.points, truth).items()})


if __name__ == "__main__":
    main()
