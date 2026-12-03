# Approaches

18 catalogue entries (`uv run squiggle list`): 16 deployable, 2 STL oracles. `locator | estimator | planner`.

| Name | Locator | Estimator | Idea | Needs | Known failure |
|---|---|---|---|---|---|
| a1-slice | colour | slice | follow the rod up in 4 mm height slices, predict next position | colour | rod must rise; greedy; merges nearby clutter |
| a2-geodesic | colour | geodesic | voxel graph of points above the donut; distance along the surface from the donut; one cross-section per 4 mm | colour | occlusion gaps; rod pointing at camera |
| a3-colourfree | size | geodesic_wide | as a2, donut found by size/shape/isolation/flat top/base visible | none | same as a2; donut centre can be ~3 cm off in depth direction |
| a4-size-slice | size | slice | colour-free donut + slice tracker | none | as a1 |
| L-trace.median | colour | legacy trace | step-by-step depth tracing (Method A) | raw frames best | stops at depth gaps |
| L-global.median | colour | legacy global | cheapest path through the point cloud, jumps gaps (A2) | | wanders onto clutter (fails on D435 comp: 3.98x length) |
| L-global.median+polish | | + polish | re-centre curve on nearby points | | |
| L-global.median+jointd | | + jointd | fit one smooth tube (B-spline + radius) to the depth | | as global |
| L-global.median+polish+jointd | | both | | | |
| L-rod.median / L-rod.single | colour | legacy rod | rod footprint in depth from the donut centre, local plane, geodesic path | | starts inside the donut (longer) |
| L-rod.median+polish | | | | | |
| L-silhouette.median | colour | legacy silhouette | mask traced in the image, lifted to 3D (mask derived from depth) | | weak with a depth-derived mask |
| L-select.median+joint | colour | legacy select | global vs silhouette by agreement + joint fit | | |
| L-rod.median@size, L-global.median+jointd@size | size | legacy | same with the colour-free locator | | |
| ORACLE-rod.median+model / +planar | colour | legacy + STL refiners | uses the rod STL / flatness | STL | NOT deployable |

Results: `outputs/bench/synth.md` (exact truth, rendered shapes), `real_ffs.md` (agreement, no truth), `truth_stl.md` (scored against the rod STL on the `comp` recordings). Interpretation and caveats are in `docs/context_pack/05_results_and_tests.md` and `08_*`.
Not implemented: approach 4 (undecided), occlusion-gap bridging, second-camera fusion.
