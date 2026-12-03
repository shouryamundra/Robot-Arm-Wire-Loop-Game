# Two rolled D435s side by side: analysis and method proposals (2026-11-28)

Status: DISCUSSION. No method chosen, nothing built, no second camera tested. Layout confirmed by the user: both units rolled 90 deg (each unit's two IR lenses stacked vertically, 50 mm apart), units side by side, B2 apart.

## Derivation from the task (2026-11-28, supersedes the method list M0-M6 below)
User: the methods were chosen almost at random. Correct: they were hardware combinations, not derived from the problem.

1. Wanted: ring poses g(t) from the donut pose past the tip, with the ring never touching the rod (tube of diameter D about an unknown curve).
2. A depth view splits space into seen-free F, seen surface, and unknown U (behind surfaces). FFS also outputs depth where only one lens sees; that must count as unknown (needs a left-right check).
3. Consistent rods G = all curves from the base that explain the seen surface, avoid F, and satisfy the priors (D constant, max size, minimum bend radius rho if assumed).
4. A plan is safe if one curve c* is within c = (ID - D)/2 - bend term - execution/calibration error of EVERY curve in G (sufficient condition; tilt ignored).
5. So: build c* and the spread of G along it. Spread <= c everywhere: execute. Otherwise take a view aimed at the widest part and intersect (G shrinks). A usable (c*, spread) exists after every view (anytime).
6. A second camera = a second view fixed BEFORE knowing where G is wide. A view chosen afterwards is at least as informative. A fixed second camera is justified only if the camera cannot be moved between captures of the still scene.
7. rho is decisive: with a bound, a hidden run L deviates about L^2/(4 rho); without one, U extends along the view ray and any hidden run needs another view. Ring passability alone gives only rho >= h^2/(8c), too weak to help.
Not built: free-space classification, left-right check, spread estimate. OPEN: may a minimum bend radius be assumed?

## Correction (2026-11-28): start from the failure condition, not from depth precision
The user objected: a second camera does not improve accuracy and costs speed, so what is it for? Agreed on accuracy. The precision and direction-weight arguments below are about ~1 mm effects against a ~15 mm margin, and methods M1-M6 were proposed before asking whether a second view is needed at all.

**Condition for the ring to slide:** (ID - D)/2  >  perception error + camera-to-robot error + execution error + h^2/(8 rho).
ID = ring hole, D = rod diameter, h = ring height, rho = tightest rod bend radius. Lab example (ID 40 ASSUMED, D 10, h 20, rho 30 assumed): margin 15 mm; bend term 1.7; perception <= ~5 (STL max errors 4-5 mm on visible rod); calibration e.g. 0.5 deg at 0.5 m = 4.4 mm (not measured); about 4 mm left. Random depth noise (sub-mm) is not what decides.

**What can break it: rod that is not seen.** Over a hidden length L the true rod can leave the interpolation by roughly L^2/(4 rho); with 10 mm to spare and rho = 30 mm, L must be < ~35 mm.

Simulation (`scripts/visibility_study.py`): 400 random rods x 5 views per rho, 10 mm rod, camera 0.5 m, elevation 10-45 deg, SELF-occlusion only. Share of trials with a hidden run > 35 mm:

| views | baseline at 0.5 m | rho 20 | rho 30 | rho 50 |
|---|---|---|---|---|
| 1 | - | 12.4% | 6.8% | 0.8% |
| 2, 17 deg apart | 15 cm | 2.5% | 1.4% | 0.2% |
| 2, 45 deg | 38 cm | 0.8% | 0.4% | 0.1% |
| 2, 90 deg | 71 cm | 0.2% | 0.0% | 0.0% |

Limits: my random rod generator (possible bias), no donut/arm/clutter occlusion, assumes the tracker is perfect on visible rod, not checked against real captures.

**Revised suggestion:** one view by default (0.115 s FFS half-res). Take a second view only when the single view fails a check (3D jump or break in the centreline, bend tighter than rho), either by moving the robot or from a second unit that runs only then. Expected time = t1 + P(fail) x t2. No cross stereo needed: the two views are merged in 3D, and their angle matters, not stereo precision. OPEN: whether such a check reliably detects a hidden section; this is the thing to test first.

## Summary (earlier analysis; see the correction above)
- Four IR lenses give six stereo pairs: 2 vertical (inside units, 50 mm), 2 horizontal (across, B2), 2 diagonal.
- Both inside-unit pairs are VERTICAL. Without cross-unit stereo, vertical rod parts get no geometric support from this layout (only projector dots / the network's prior).
- The likely gain is robustness (two viewpoints, two directions, cross-checking) more than precision.
- Needs: second unit, rigid mount, A-to-B calibration, rectification code, multi-pair runner, fusion.

## Terms
- baseline B: distance between two lenses. disparity d: sideways shift of a point between the two images, d = f B / z (f = 648.4 px at 1280x720).
- rectify: warp two images so the same point lies on the same image row in both; FFS needs this and searches along the row only.

## "Stereo of stereo"
Stereo runs on raw IR images, not on depth outputs. Three readings:
1. Fuse: each unit computes its own depth; merge the two 3D point sets (needs A-to-B transform).
2. Cross stereo: stereo between a lens of unit A and a lens of unit B (new pairs, longer baseline).
3. Guided cross stereo: unit depth predicts where to search in the cross pair.

## Pipeline
Once: mount rigidly -> capture a ChArUco board with all four IR lenses, projectors off, many poses -> solve A-to-B (factory intrinsics fixed) -> rectification maps per cross pair -> check row alignment.
Note: for rolled sensors `cv2.stereoRectify` would see a vertical pair in sensor coordinates; rotate images (and intrinsics) 90 deg first so the world is upright, then rectify.
Per shot: grab 4 IR -> (cross pairs) rotate, rectify, subtract a constant shift -> FFS per pair -> 3D points in unit A frame -> do the cylinder-radius correction along EACH camera's own rays BEFORE merging (current estimators assume one camera at the origin) -> consistency check -> fuse -> rod centreline -> ring trajectory.

## Numbers (worked)
Rolled unit field of view: 58 deg wide, 89 deg tall.

| z (m) | one view (w x h, cm) | overlap B2=10 / 15 / 20 cm |
|---|---|---|
| 0.4 | 44 x 79 | 34 / 29 / 24 |
| 0.5 | 56 x 99 | 46 / 41 / 36 |
| 0.7 | 78 x 138 | 68 / 63 / 58 |

A 25 cm plate fits in both views from z = 0.32 / 0.36 / 0.41 m (B2 = 10/15/20). Toe-in to centre both on z=0.5: 5.7 / 8.5 / 11.3 deg per unit.

Disparity for z = 0.40-0.70 m, and after subtracting a constant shift d(0.75 m):

| B | disparity px | shift | remaining px |
|---|---|---|---|
| 5 cm | 46-81 | 43 | 3-38 |
| 10 cm | 93-162 | 86 | 7-76 |
| 15 cm | 139-243 | 129 | 10-114 |
| 20 cm | 185-324 | 172 | 13-152 |

(The constant shift is standard; things farther than 0.75 m then get invalid negative disparity and must be masked. Not tested here.)

Random depth error sigma_z = z^2 sigma_d / (f B); at z=0.5, sigma_d=0.1 px: 0.77 / 0.39 / 0.26 / 0.19 mm for B = 5 / 10 / 15 / 20 cm. Measured total errors on one unit are 1.7-3.3 mm mean (STL scored), so systematic error probably dominates; a longer baseline may not improve the total.

Calibration sensitivity (angle error a): row offset f*a; depth error z^2 a / B2.

| angle error | row offset | depth error at 0.5 m, B2=10 / 15 cm |
|---|---|---|
| 0.02 deg | 0.23 px | 0.9 / 0.6 mm |
| 0.05 deg | 0.57 px | 2.2 / 1.5 mm |
| 0.10 deg | 1.13 px | 4.4 / 2.9 mm |

Viewpoints: B2=15 cm at 0.5 m = 17 deg apart; a point 3 cm behind another moves 9 mm relative to it (about one rod diameter).

Direction weights: noise-only model, weight proportional to B^2 sin^2(phi), phi = angle between the rod's image direction and the pair's baseline. B2=15, in units of one vertical pair at its best:

| rod part | 2 vertical | 2 horizontal | diag a | diag b |
|---|---|---|---|---|
| vertical | 0 | 18.1 | 9.0 | 9.0 |
| 45 deg | 1.0 | 9.0 | 2.0 | 8.0 |
| horizontal | 2.0 | 0 | 1.0 | 1.0 |

Caveat: the model assumes the only texture is the rod's edge. Projector dots add texture in all directions and weaken this effect.

Compute (Fast-FFS, one RTX 2080, this Python wrapper, 1280x720): 403 ms per pair at full resolution (8 iterations), 336 ms at 4 iterations; half resolution 115 / 97 ms (median disparity difference to full-res 0.19 px, p90 2.1 px). 2 / 4 / 6 pairs: about 0.8 / 1.6 / 2.4 s full, 0.23 / 0.46 / 0.69 s half, run one after another.

Data rate: 4 x 1280x720 8-bit at 15 fps = 55 MB/s (USB 3 needed).

## Evidence from one rolled capture (weak)
Same `comp` rod, STL scored (registration uses the same depth data):

| capture | distance | a2 mean / coverage | a3 mean / coverage | inlier median |
|---|---|---|---|---|
| upright `d435/comp` | 0.42 m | 2.5 mm / 1.00 | 2.5 mm / 1.00 | 1.3 mm |
| rolled `tilt_test2` | 0.27 m | 3.6 mm / 0.86 | 3.5 mm / 0.91 | 2.3 mm |

Different viewpoint and distance, one capture each: not a controlled test. The rolled FFS depth image looks complete along the whole rod (checked by eye).

Median distance to STL by angle phi between rod and baseline, rolled capture (n = centreline bins):

| estimator | phi 0-20 (near parallel) | 20-45 | 45-90 |
|---|---|---|---|
| a2 | 4.5 mm (n=17) | 4.2 (16) | 2.8 (32) |
| a3 | 2.2 mm (n=16) | 1.3 (16) | 1.5 (32) |

a2 follows the theory, a3 only weakly. The upright capture has just 1 near-parallel bin, so it says nothing. Position along the rod is confounded with angle.

## Advantages
1. Both directions measurable (only with cross pairs).
2. 2-4x longer baseline: less random depth noise.
3. Two viewpoints 11-23 deg apart: fewer self-occlusions, more donut surface seen.
4. Portrait view (89 deg tall) suits a tall pole.
5. Independent estimates: disagreement flags bad depth before an open-loop move.

## Disadvantages
1. A-to-B calibration needed; sensitive to mount movement.
2. Narrower overlap (58 deg wide views).
3. Large disparities: need constant shift or half resolution.
4. Thin rod over a wide baseline: background behind the rod differs between views (about 12-24 px for 5 cm depth gap, B2 10-20 cm, against a 13 px rod at 0.5 m). FFS behaviour unknown.
5. 2-6x compute.
6. Both inside-unit pairs are vertical (see Summary).
7. A rod pointing at the camera stays hard: 17 deg between views turns a 5 cm segment into only about 7 mm of image length per unit.

## Still needed
Second D435 (availability unknown); rigid bracket; flat ChArUco board; two USB 3 ports; no sync cable for a still scene (needed if the rig moves during capture); both projectors on is expected to be fine per Intel's multi-camera notes (not tested); code: calibration, rectification, multi-pair runner, per-camera correction + fusion; tape roll outer/inner diameter and height (ask the user before the next real run).

## Methods to discuss
| id | idea | pairs used | needs | main risk |
|---|---|---|---|---|
| M0 | one upright unit (today). Comparison baseline | 1 | nothing | rod parallel to baseline, occlusion |
| M1 | merge both units' own depth | 2 vertical | rough calibration, can refine by ICP | no help on vertical rod parts |
| M2 | M1 + horizontal cross pairs, fused by direction weight B^2 sin^2(phi) | 4 (6 with diagonals) | good calibration | thin rod over wide baseline; compute |
| M3 | guided cross stereo: unit depth pre-warps the cross pair, FFS finds the leftover shift | 2 + 2 | good calibration, offset so leftover stays positive | warp artefacts at rod edges; errors carried over |
| M4 | rod-only multi-camera check: for each centreline point slide along its ray, pick the depth where small patches agree best across all lenses (sum of costs vs inverse depth, Okutomi & Kanade 1993) | all 6, ~70 points | good calibration, one starting depth map | patch on a 13 px rod picks up background; needs texture |
| M5 | curve triangulation: find the rod's 2D centreline in each image, intersect along matching rows, triangulate | all | good calibration, 2D rod mask (from depth) | wrong matches where the rod crosses a row twice; occlusion. Gives the axis directly (no radius correction) |
| M6 | different layout: one unit upright + one rolled, merge | 2 (one each direction) | rough calibration | short baselines; upright unit only 58 deg tall |

Agent's suggestion: try M6 first (both directions from factory-calibrated pairs, least to go wrong; cross pairs can still be added). If the side-by-side rolled layout stays: M2, then M4 if the rod depth is still poor. First experiment either way: same static scene (the new squiggle), compare M0 against the candidate, with projector on and off.

## Open
- Which method first? Is a second D435 available?
- Donut localisation without a trained detector (torus fit with known size) is still undiscussed/unbuilt.

Sources: Okutomi & Kanade, "A Multiple-Baseline Stereo", TPAMI 15(4), 1993 (https://www.ri.cmu.edu/publications/a-multiple-baseline-stereo); Intel D400 multi-camera page (https://www.intel.com/content/www/us/en/support/articles/000028140.html) (read as search excerpts only).
