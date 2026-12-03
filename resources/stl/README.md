# STL files: GROUND TRUTH / SCORING ONLY

The competition does NOT provide the rod STL. Nothing in `src/squiggle` outside `eval/` (and the vendored `_legacy/.../rod_model.py` used only by the `!oracle` refiners) may read these files;
`tests/test_real_regression.py::test_every_deployable_approach_runs_without_the_rod_stl` runs every deployable approach with the STL path broken to prove it.
| File | What |
|---|---|
| `00_half_scale_original_base_rod.stl` | half-scale base plate + zig-zag rod (mm, z up from the plate underside, plate top at z = 2.5 mm, rod radius 5 mm). Matches the `comp` recordings |
| `00_half_scale_original_ring.stl` | half-scale ring |
| `Donut.STL` | full-size donut (OD 100 / ID 50 / 25 mm; also given by the rules, so the donut geometry is allowed as a prior) |
