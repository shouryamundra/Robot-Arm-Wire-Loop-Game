"""The refactored approaches must reproduce the numbers of the original scripts (outputs/legacy_geom_out/*.npz) on a real recording."""
import os

import numpy as np

from conftest import REC, ROOT, needs_data
from squiggle import APPROACHES, ObjectSpec, load_recording
from squiggle.eval.metrics import centerline_error

OLD = os.path.join(ROOT, "outputs", "legacy_geom_out")
SPEC = ObjectSpec.lab_tape_roll()


@needs_data
def test_new_code_matches_original_scripts():
    obs = load_recording(REC, "ffs")
    for name, f in [("a1-slice", "d405_helix_ffs.npz"), ("a2-geodesic", "d405_helix_a2_ffs.npz"), ("a3-colourfree", "d405_helix_a3_ffs.npz")]:
        old = np.load(os.path.join(OLD, f))["centreline"]; res = APPROACHES[name].run(obs, SPEC, plan=False)
        e = centerline_error(res.centerline.points, old)
        assert e["mean"] < 0.5 and e["max"] < 3 and abs(e["length_ratio"] - 1) < 0.03, (name, e)


@needs_data
def test_every_deployable_approach_runs_without_the_rod_stl(monkeypatch):
    """Proof that no deployable approach reads the rod STL: point it at a file that does not exist."""
    monkeypatch.setenv("SQUIGGLE_ROD_STL", "/nonexistent/rod.stl")
    import importlib, squiggle._legacy.tube_extract.rod_model as rm
    importlib.reload(rm)
    obs = load_recording(REC, "ffs", frames=True)
    for n in [n for n, a in APPROACHES.items() if a.deployable]:
        res = APPROACHES[n].run(obs, SPEC)
        assert res.error is None and res.centerline.ok and res.trajectory is not None, (n, res.error)
    importlib.reload(rm)
