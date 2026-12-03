# Changelog / session notes (newest first). Update after each session.

## 2026-11-26
- Created this project folder: consolidated code, data (hard links), rules, STL (truth only), FFS, legacy projects, context pack, chat logs.
- New package `squiggle`: types, registries, three donut locators (colour, size, given), estimators (slice, geodesic, geodesic_wide, 12 legacy + 2 oracle adapters), planner `ring`, IO, FFS wrapper, synthetic renderer with truth, STL-based scoring, benchmarks, CLI, tests (8 pass).
- Regression: the refactored approaches 1-3 reproduce the original scripts on d405/helix.
- Found and excluded: the legacy "best" method `rod.median+model` uses the rod STL (oracle, not deployable).
- First real ground-truth scores (STL registered on the `comp` recordings; helix/line have no STL): see `outputs/bench/truth_stl.md`. Registration needed a front-surface constraint (without it the fit can sit one rod diameter in front of the true axis).
- User feedback: approach 4 (planning) ideas were over-engineered; papers are for inspiration. User uploaded the ARC rules and CosyPose (2008.08465): RGB-only 6D pose for known CAD objects; not an after-stereo depth method; only possibly useful for the donut and for two-camera relative pose (see `resources/papers/README.md`).
- Removed an unreliable 'clutter clearance' check from the planner (the FFS edge halo around the rod made it flag every plan).
- Legacy trace/global/silhouette/select return no centreline on synthetic renders (they fit their own dominant plane; not investigated).
- User will print a new squiggle that breaks all assumptions; tests so far are biased (same author, tape-roll donut, tuned on 6 recordings).

## 2026-11-26 (later) — donut size is an input, rod diameter is measured
User: tube and donut diameters can change; donut values will be supplied, pipe diameter unknown; ignore arm DOF, planning only; a working trajectory is enough (not a path).
- `ObjectSpec.custom(...)`/`from_file(json)`; `specs/{tape_roll,rule_donut}.json`; `squiggle run ... --spec <preset|file.json>`.
- Planner clearance now uses the spec's torus (major (OD+ID)/4, minor (OD-ID)/4) instead of fixed constants x scale (`Donut.R_major/r_minor`, `planner._clearances(R, r)`).
- Rod diameter is never assumed: the centerline estimators measure the radius (d435 comp: 4.6 mm measured, ~5 mm true); `spec.rod_diameter` is only a fallback.
- Not changed: arm/DOF/controls (out of scope), frame calibration. Test added (9 pass).

## 2026-11-28 — vertical / two-unit stereo check (D435 comp pair, FFS, 1280x720)
- FFS only searches along image x. Vertical-shift pair fed unchanged: median disparity error 46 px, 91% of pixels >3 px. Same pair rotated 90 deg so the shift is along x: identical to the horizontal result (0.00 px). So any pair (rolled unit, or two units side by side) works if rectified/rotated so the epipolar direction is image x.
- Added disparity (right image shifted s px; only a crude stand-in for a wide baseline, no occlusion/appearance change): scale 1.0 fine at 81 px, p90 16.5 px at 186 px, broken at 279+; scale 0.5 holds to 402 px (median 0.3 px, p90 3 px, ~10% >3 px).
- Code: `stereo/ffs.py` import order fixed (crashed with `No module named core`), scale != 1 now returns a map at the input size.
- NOT tested: real second camera, extrinsic calibration, projector crosstalk, thin-rod behaviour at wide baseline.

## 2026-11-28 — two rolled D435s side by side: analysis, no code
- New `docs/TWO_CAMERA_RIG.md`: layout confirmed by the user, six pairs, worked numbers (FOV, disparity, calibration sensitivity, direction weights), methods M0-M6 for discussion. Nothing chosen or built.
- Measured: FFS 403 ms/pair at 1280x720, 115 ms at half res (RTX 2080). Rolled `tilt_test2` vs upright `comp`, STL scored: 3.5-3.6 mm (cov 0.86-0.91) vs 2.5 mm (cov 1.00); uncontrolled, one capture each.

## 2026-11-28 (later) — second camera: argument corrected
- User: second camera does not help accuracy and costs speed. Agreed on accuracy; the case rests only on hidden rod.
- `scripts/visibility_study.py` (simulation, self-occlusion only): hidden run > 35 mm in 6.8% of trials with one view, 1.4% with a second view 17 deg away, ~0% at 90 deg (bend radius 30 mm).
- Revised suggestion: single view by default, second view only on a failed check. Detecting that failure is untested.
- Second camera, final reasoning: derived from the set of rods consistent with the view (docs/TWO_CAMERA_RIG.md, "Derivation"). Fixed second camera justified only if the camera cannot move. Open: minimum bend radius assumption.
- New `docs/PROBLEM_AND_PROOFS.md`: problem statement, five claims with proofs, hardware condition, next step (gap detector). Nothing built.

## 2026-12-01 — status page
- New `docs/STATUS.md` (read first): pipeline stages with state and open items; second-camera thread parked; hidden-section detector not needed now; next candidate is donut pose from depth (torus fit).
- 2026-12-01: measured error vs baseline-limited noise on four STL-scored recordings: no relationship (see docs/STATUS.md). Supports "second camera gives no accuracy gain".
