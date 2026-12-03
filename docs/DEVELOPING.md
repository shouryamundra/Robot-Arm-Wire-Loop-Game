# Developing

- **Run tests:** `make test`. `test_real_regression` checks the three new approaches reproduce the original scripts' output (`outputs/legacy_geom_out`) and that every deployable approach runs with the rod STL path broken.
- **New estimator:** `src/squiggle/centerline/my_method.py` with `@ESTIMATORS.register("mine") def mine(obs, donut, spec) -> Centerline`; import it in `centerline/__init__.py`; add `_add(Approach("a5-mine", "size", "mine"))`. Return `Centerline(np.zeros((0,3)), meta={"failed": ...})` instead of raising when nothing is found.
- **New donut locator:** same with `LOCATORS`; return a `DonutPose` (set `body` = pixels that are donut so estimators never treat them as rod).
- **Legacy library** (`src/squiggle/_legacy/tube_extract`, vendored from `legacy/ring_on_tube/tube_extract`): pipelines are spec strings `estimator.filter+refiner`; `centerline/legacy.py` wraps 12 of them + 2 oracles. Only change vendored code to fix paths (rod_model.py STL path env `SQUIGGLE_ROD_STL`).
- **ORACLE approaches** (`ORACLE-*`, refiners `model`, `planar`) use the rod STL / its flatness: reference numbers only, `deployable=False`, excluded from default benchmarks (`--all` includes them).
- **Honesty rules:** never tune parameters on the six main recordings and then call them validated; the user's printed squiggle is the real test. Scores on synthetic scenes share assumptions with the code. Agreement between approaches is not accuracy.
- **Keep `docs/CHANGELOG.md` and `docs/STATUS.md` current after each session.**
