"""Ground-truth checks on rendered scenes. These document the known behaviour, including the known FAILURES of approach 1."""
import pytest

from squiggle import APPROACHES, ObjectSpec
from squiggle.eval.metrics import centerline_error
from squiggle.pipeline import Approach
from squiggle.sim import make_observation

SPEC = ObjectSpec.lab_tape_roll()


def _score(name, shape):
    obs, truth = make_observation(shape); a = APPROACHES[name]
    if a.locator == "colour": a = Approach(a.name, "given", a.estimator, a.planner)
    return centerline_error(a.run(obs, SPEC, plan=False).centerline.points, truth["path_camera"])


def test_gentle_s_is_solved_by_all_new_approaches():
    for n in ["a1-slice", "a2-geodesic", "a3-colourfree"]:
        e = _score(n, "S_control"); assert e["mean"] < 2 and e["coverage"] > 0.95, (n, e)


def test_graph_approaches_handle_a_horizontal_run_but_the_slice_tracker_does_not():
    assert _score("a2-geodesic", "horizontal_run")["coverage"] > 0.95
    assert _score("a3-colourfree", "horizontal_run")["coverage"] > 0.95
    assert _score("a1-slice", "horizontal_run")["coverage"] < 0.5          # known failure: rod must rise
