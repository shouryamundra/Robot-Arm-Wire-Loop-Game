# Results (2026-11-26). Read the caveats first.

**Caveats.** (1) The synthetic scenes were written by the same author as the code and use the tape-roll donut. (2) Real-data truth exists only for the `comp` rod (STL), only on 3 recordings, and the STL registration is itself fitted to the same depth data. (3) Agreement between approaches is not accuracy. (4) All parameters were set while looking at these recordings; the user's new printed squiggle is the real test.

## A. Scored against the rod STL (real data, `outputs/bench/truth_stl.md`; mm, mean over the estimate; coverage = share of the STL path within 5 mm)
STL registration quality is good on `comp` (STL centreline visible 0.93, inlier median 1.0-1.4 mm) and bad on `helix`/`line` (visible 0.4-0.55: no STL for those rods, skipped).
| approach | d405/comp | d435/comp | d405/comp_side (camera at the side) |
|---|---|---|---|
| a2-geodesic | 1.7 (cov 1.00) | 2.5 (1.00) | 3.3 (0.74) |
| a3-colourfree | 1.7 (0.99) | 2.5 (1.00) | 3.3 (0.74) |
| a1-slice | 3.3 (0.81) | 3.7 (0.76) | 3.3 (0.77) |
| a4-size-slice | 3.3 (0.81) | 3.9 (0.76) | 3.3 (0.78) |
| L-global.median+jointd | 2.4 (1.00) | **130 (fails, 4.0x length)** | **191 (fails)** |
| L-select.median+joint | 2.2 | **124 (fails)** | **190 (fails)** |
| L-rod.median | 2.7 | 5.2 | 4.7 |
| L-rod.median@size | 2.9 | 3.8 | n/a |
| L-trace.median | 2.6 | 4.2 | 3.9 |
Findings: the graph approaches (a2/a3) are the most accurate here (1.7-3.3 mm); the legacy `global` family and `select` wander onto background clutter on the D435 and side captures (3-4.7x the true length); the legacy `rod` family is robust but starts inside the donut (length ratio 1.1-1.2) and has larger max error near the donut (17-24 mm). The side view loses ~26% of the rod (coverage 0.74 for a2/a3): single-view occlusion.
The mean error 1.7 mm on the D405 includes a convention difference (STL axis vs the pi/4 r surface correction); do not read it as sensor accuracy.

## B. Synthetic ground truth (`outputs/bench/synth.md`; coverage of the true path, mean error mm in brackets)
| shape | a1 | a2 | a3 | L-rod.median |
|---|---|---|---|---|
| S_control (gentle S) | 1.00 (1.0) | 1.00 (0.4) | 0.99 (0.4) | 1.00 (1.9) |
| horizontal_run | **0.22** (4.4) | 1.00 (0.6) | 0.99 (0.6) | 1.00 (1.8) |
| overhang_down | **0.48** (2.8) | 1.00 (0.5) | 0.99 (0.5) | 1.00 (1.8) |
| zigzag_3d | 0.72 (3.5) | 1.00 (0.5) | 0.99 (0.5) | 1.00 (2.9) |
| loop | **0.26** (2.6) | **0.74** (0.6) | **0.74** (0.6) | **0.75** (1.8) |
| toward_camera | **0.25** | **0.26** | **0.24** | **0.24** |
| S_clutter_touch | 0.92 (3.1) | 1.00 (0.4) | 0.99 (0.4) | 1.00 (2.0) |
Approach 1 breaks on every shape that is not a gentle rising curve. All approaches fail on a rod pointing at the camera (single view cannot see it) and lose the part of a loop that is hidden behind the rod's own front surface (occlusion gap). Needs a second view or gap bridging.
Legacy `trace`, `global`, `silhouette`, `select` return no centreline on the synthetic renders ("fewer than 50 candidate points": they fit their own dominant plane, which is the synthetic wall/table mix; not investigated further, they do work on real data). Their synthetic columns are therefore empty.

## C. Real recordings without truth (`outputs/bench/real_ffs.md`, 11 recordings incl. the unusable ones)
Per recording and approach: bins, length, plan feasibility, min clearance, time, agreement with the other approaches, straightness on the straight rod (0.3-0.6 mm rms for most). The set includes unusable captures (D435 aimed at the ceiling, a moving-camera tilt), so
averages over all 11 mix good and bad scenes: use the per-recording table. Across all 11: errors/crashes 0-1 per approach; mean time per approach: a1 0.16 s, a2 0.4 s, legacy rod 0.3-0.5 s, legacy global+jointd 2.2 s, colour-free locator adds ~2.3 s (plane search + disc match).
Legacy `global`/`select` lengths average 56-70 cm for rods of 20-30 cm: they wander (see section A).

## What is NOT shown
Behaviour on a different squiggle, with the real rule donut, with a real pole diameter, with a moving/other camera pose, any robot execution, or the second camera.

## C. Depth source and donut locator check (2026-12-01; `scripts/best_algo_check.py`)
STL-scored mean error mm (coverage), a2 / a3 on FFS depth vs the camera's own depth:
| recording | FFS a2 / a3 | camera a2 / a3 |
|---|---|---|
| d405/comp | 1.7 (1.00) / 1.7 (0.99) | 7.6 (0.49) / 7.5 (0.51) |
| d435/comp | 2.5 (1.00) / 2.5 (1.00) | 3.7 (0.82) / 3.6 (0.83) |
| d405/comp_side | 3.3 (0.75) / 3.3 (0.75) | 10.8 (0.16) / fails |
Donut centre, colour locator vs colour-free locator (FFS depth), 3D distance apart: 2-7 mm on d405 comp/helix/line, d435 helix/line, d405 comp_side; 14 mm d435/comp; 26 mm d435 tilt_test2 (colour locator radius 53 mm: half the donut shadowed); 245 mm d405/side_test (colour locator picked a non-donut, radius 7 mm). Agreement, not accuracy. The "in plane" column of the script output compares coordinates from two different plane frames and is meaningless.
