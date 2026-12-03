import numpy as np
import pytest

import squiggle
from squiggle import APPROACHES, ObjectSpec, deployable
from squiggle.registry import ESTIMATORS, LOCATORS, PLANNERS, Registry


def test_registry_rejects_duplicates_and_unknown():
    r = Registry("x"); r.register("a")(lambda: 1)
    with pytest.raises(KeyError): r.register("a")(lambda: 2)
    with pytest.raises(KeyError): r.build("b")


def test_catalogue_is_consistent():
    assert len(deployable()) >= 14                                   # the user wants 10+ approaches
    for a in APPROACHES.values():
        assert a.locator in LOCATORS and a.estimator in ESTIMATORS and a.planner in PLANNERS
    assert all(not a.deployable for n, a in APPROACHES.items() if n.startswith("ORACLE"))       # STL-dependent ones are never deployable
    assert not any("oracle" in APPROACHES[n].estimator for n in deployable())


def test_object_specs_follow_the_rules():
    s = ObjectSpec.rule_full()                                       # ARC Events Manual 3.2.4.4: OD 100, ID 50, thickness 25, pole 456 tall
    assert (s.donut_outer_r, s.donut_inner_r, s.donut_thickness, s.max_height) == (0.05, 0.025, 0.025, 0.456)
    assert ObjectSpec.lab_half().scale == 0.5


def test_baseframe_roundtrip():
    from squiggle.types import BaseFrame
    f = BaseFrame.from_normal([0, -1, 0.1], [0.1, 0.2, 0.5]); q = np.array([[0.01, 0.02, 0.03]])
    assert np.allclose(f.coords(f.to_camera(q)), q)


def test_spec_file_and_planner_dims(tmp_path):
    from squiggle import ObjectSpec
    s = ObjectSpec.from_file("specs/rule_donut.json")
    assert abs(s.ring_R - 0.0375) < 1e-9 and abs(s.ring_r - 0.0125) < 1e-9 and s.rod_diameter is None
    t = ObjectSpec.from_file("specs/tape_roll.json")
    assert abs(t.ring_R - 0.0275) < 1e-9 and abs(t.ring_r - 0.0075) < 1e-9
