# Where we are (2026-12-01). Read this first.

Constraints stated by the user (2026-12-01): (1) the robot drives to a pose, STOPS some distance from the squiggle and does not move; it computes once, then does one entire motion. Moving the camera for a second view cannot be assumed. (2) The deliverable is just the centerline (ordered points) in the camera frame of one RealSense; mapping to the robot is downstream. (3) The donut is NOT known to be yellow; colour was only an assumption in the early methods.

Goal: camera/depth in, trajectory of ring poses out that slides the donut up and off an unknown squiggle, open loop. Arm control is out of scope for now. Donut dimensions are supplied per run (`specs/*.json`); rod diameter is measured; STL is for scoring only.

## The pipeline and its state
| # | Stage | State | Evidence | Open |
|---|---|---|---|---|
| 1 | Depth: FFS on the D435 IR pair | works; one camera is enough | 0.40 s/pair full res, 0.115 s half res (RTX 2080) | none for now |
| 2 | Donut pose (centre + axis) | colour locator (yellow only) and colour-free `size` locator exist; no learned detector | donut-detector/ has SAM3/YOLOE servers, no finished model | `size` centre up to ~3 cm off in depth (synthetic); assumes donut lying flat on the plate; not tested on the rule donut; **the user's question "how do we find the donut without assuming we know it" is still unanswered** |
| 3 | Rod centreline | a2 / a3 (graph / geodesic): 1.7-3.3 mm mean on `comp` | STL-scored, `docs/RESULTS.md` | hidden or toward-camera rod fails; new printed squiggle untested; STL truth only for `comp` |
| 4 | Ring trajectory | ring on the centreline, axis = tangent, clearance check, runs 7.5 cm past the tip | tests pass | never run on a robot; camera-to-robot calibration unknown |

## Two cameras vs one, under "robot stops, never moves" (2026-12-01)
- Accuracy: no gain expected (ring play ~15 mm vs rod error 2-5 mm). The only benefit is hidden rod. With no camera motion the only second view is a fixed second camera.
- Simulation (self-occlusion only, random rods, ring-passable bend radius 30 mm): hidden run > 50 mm in 2.9% of one-view cases vs 0.7% with a second view 17 deg (~15 cm) away. Cost: calibration (0.5 deg error = 4.4 mm at 0.5 m), merge code, 2x FFS time, a bump silently corrupts the centerline.
- Decision rule: build and finish the single-camera centerline first; measure the real hidden-rod rate p on the new squiggle by placing ONE camera at several azimuths (test captures only). Add a second camera only if p is above what is acceptable.
- If two cameras: mount them upright side by side (horizontal baselines perpendicular to a mostly vertical pole; horizontal displacement uncovers non-horizontal occluders); use camera 2 only to fill gaps in camera 1's centerline, output stays in camera 1's frame. Rolled orientation only if the vertical field of view is needed.
- Check done: measured rod error does NOT follow baseline-limited depth noise (noise-only sigma_z = z^2 sigma_d/(f B), sigma_d = 0.1 px; STL-scored mean error of a2):

  | recording | z m | f*B | noise-only mm | measured mm |
  |---|---|---|---|---|
  | D405 comp upright | 0.36 | 11.6 | 1.11 | 1.7 |
  | D435 comp upright | 0.42 | 32.3 | 0.54 | 2.5 |
  | D405 comp_side | 0.47 | 11.6 | 1.95 | 3.3 |
  | D435 rolled 90 | 0.27 | 32.3 | 0.22 | 3.6 |

  The recording with the smallest predicted noise has the largest error, and the D405 (shortest baseline) the smallest. Measured error is 1.5-16x the noise-only value, so a longer baseline would not remove it. Caveats: four points, different cameras and poses, the STL registration itself contributes 1.3-2.3 mm (inlier median), sigma_d assumed.

## The side thread: second camera (parked)
Question: do two D435s (rolled, side by side) help? Conclusion (`docs/PROBLEM_AND_PROOFS.md`): not for accuracy (ring play ~15 mm vs perception error 2-5 mm). Only for rod hidden behind itself, which a moved camera also fixes. The "hidden-section detector" belongs to this thread only. Decision: not needed now; parked. `docs/TWO_CAMERA_RIG.md` has the numbers (its M0-M6 list is superseded).

## Next step candidate
Stage 2: donut pose from depth by fitting the known torus (dimensions from the spec) to points near the base plane, with no colour and no trained model; a learned detector only as a coarse hint if needed. Test on the six recordings.

## Output frame (checked 2026-12-01)
Trajectory = RealSense depth frame = left infrared imager optical frame (x right, y down, z forward), per the librealsense projection docs (each stream has its own 3D space, origin at the imager centre; depth cloud is in the depth stream's space). FFS depth is computed on the left IR image, so it is in that frame. Colour is a separate sensor: on the D435 the extrinsic is 14.7 mm in x, so projecting the trajectory on the raw colour image without X_color = R X + t gives a 60-100 px shift; with the extrinsic the line lands on the rod (mean grey under the line 39 / 21 vs 88 / 103 without it). D405: colour = left imager, 3 px. Not verified: the D435 datasheet's depth-origin offset along z (docs not readable here) -- irrelevant for the camera-frame output, matters only for camera-to-robot calibration.

## Waypoint spacing (2026-12-02)
STL (comp) rod: diameter 10.0 mm, tightest bend radius 23.5 mm. Robot moving in straight lines between waypoints: max error from the true curve 0.33 / 0.52 / 1.2 / 2.1 / 4.4 mm at 8 / 10 / 15 / 20 / 30 mm spacing (= s^2/8R). Use 10 mm. Other rod: s = sqrt(8 R e). `scripts/waypoint_spacing.py` -> `outputs/waypoints/spacing.png`.
Live rod (d435/live1) is a different shape than the STL (visible 0.34); diameter 9.6 mm from colour-image edges vs 9.3 mm from the estimator; its bend radius is not measured.
Correction on the live test: the trajectory is centred in the left-IR and FFS depth images (median offset 0.2 mm, p90 0.5 mm) but in the RAW COLOUR image it is off by median 1.2 mm, max 2.2 mm (mostly a constant ~5 px shift, probably IR-to-colour calibration; cause not verified). The output frame is the IR/depth frame.

## Loopbacks, a3_roi on synthetic depth (2026-12-02; sim has 1 mm noise, no FFS edge halo)
No upward assumption (order = distance along the rod surface). Covered: comes back down 0.99; U with strands 19 / 11 mm surface gap 0.98-0.99; return strand partly behind 0.99 (mean 2.3 mm); U with 4 mm gap 0.18 (graph shortcut, link 7 mm; a ring could not pass strands that close anyway); full loop that passes behind itself 0.74 (stops at the hidden bit); toward camera 0.24; horizontal run 0.57 with the tape-roll box (max_width 0.13), 0.99 with 0.22. One touching distractor and one near distractor: 0.99.
Ideas not built/tested against clutter: rod-shape checks (constant radius, bend limit) first; IR-image segmentation; colour learned from the first cm of rod; second camera mainly for hidden rod. Figure: outputs/loops/loopbacks.png.

## Why loop / toward-camera fail; cues without a model (2026-12-02; nothing changed in the tracer)
Toward camera (sim): the run lies on the line of sight, 94 mm with no depth points. Tilted 5 / 10 / 20 deg off it: covered 0.81 / 0.94 / 0.99.
Loop (sim): short hidden patch where it passes behind itself (closest seen points across it 20 mm). Link 15 mm: 0.74; 20-25 mm: 0.44-0.45 (shortcut to the front strand). `max_height` is only a box ceiling; it is never used to check the trace reached it.
Rod colour learned from the first 5 cm (hidden-from-colour-camera pixels removed): red rods (live1, helix) rest of rod 52-58%, other box pixels 0%; black rods (comp x2, tilt_test2) rod 85-97% but others 50-99%. IR brightness: others 30-100%, not useful.
Depth-jump split (adjacent pixels > 4 mm apart cut; keep pieces holding the first 5 cm), 5 real recordings: rod 100%, other box pixels 0. "Rod" = pixels near the a3_roi trace (not independent truth); no real object touches the rod. Sim object attached behind the rod: excluded. Side contact at equal depth would merge (reasoning, untested). Figure: outputs/loops/cues.png.

## Depth-jump split seeded from the donut only (2026-12-02; scratch test, tracer unchanged)
Seed = box pixels just over the donut (no trace needed). 5 real recordings: a3_roi with the split gives the same trace (max difference 0.4 mm), i.e. no gain on current data.
Synthetic S rod + object, covered plain -> split: second rod alongside with 4 mm gap 0.40 -> 0.99; bar crossing behind (1 mm gap) 0.99 / 0.99; bar ending 4 mm beside 0.99 / 0.99; bar touching from the side 0.98 / 0.98 (8 mm max error both). Does nothing for hidden rod.

## a4 (first called a3_split) added; live test d435/live3 (2026-12-02)
`scripts/a4.py` = a3_roi + depth-jump split seeded just over the donut (a3_roi untouched). Fresh D435 capture (black rod, camera rolled, hand/cables behind): a3_roi and a4 both 64 centerline points, 27.4 cm, radius 4.5 mm, max difference 0.2 mm; split dropped 665 of 6221 box pixels. No ground truth. Overlay outputs/overlay/d435_live3.png (raw colour shows the same sideways shift as live1; centred in left IR).
Not tested: a thin object crossing IN FRONT of the rod -- the split should cut there while a3_roi can bridge up to 7 mm (reasoning).
`data/recordings/d435/live2` is a partial capture (stopped midway), do not use.

## Live script, latency, Orin export (2026-12-02)
`scripts/live.py` (use the robot_data ffs venv python): D435 -> FFS -> a4 (or --method a3_roi); prints x y z every 1 cm (--spacing), timings on stderr; --save writes data/runs/<time>/. Three early runs data/runs/20261202_1932* and one 193332 are from testing it.
`deploy/orin/` + `deploy/rod_orin.tar.gz` (68 MB): self-contained export (rod.py, depth.py, tracer.py, model code, weights, sample pair, setup_orin.sh, README). Prints x y z and `# latency_ms ...` lines; `--bench N` needs no camera. IR streams only. NEVER RUN ON A JETSON.
Differences from the project pipeline: donut search uses every 4th point + 200 RANSAC samples (a4: all, 800; <= 0.3 mm change on 8 recordings, 4.4 s -> 0.9 s); no torch.compile/triton, with the cost volume rebuilt disparity by disparity (without that it ran out of GPU memory on the 8 GB card); per-pixel median on GPU (identical to numpy). Output vs project pipeline on live3: 34 points, max 0.1 mm; depth median difference 0.012 mm.
PC (i7-8700K, RTX 2080) per shot: capture 2.0 s (30 frames, 15 fps; 1.0 s with --fps 30, 0.8 mm median diff, one try) | median 0.03 | depth 0.40 | trajectory 0.9-1.0 (donut search 0.7-0.9, trace 0.05) | total 3.4 s (2.5 s at 30 fps). Old project path: median 0.46 s, trajectory 4.4-4.8 s. GPU 2.5 GB used / 3.1 reserved, RAM 1.8 GB.
Cheaper depth settings vs default: --frames 10: median diff 0.1-1.2 mm, p95 <= 8 mm; --scale 0.5: 1-4 mm, p95 <= 13 mm, donut not found on 1 of 5.
Jetson research: only published FFS Jetson numbers found are AGX Orin 64 GB, TensorRT FP16 (arXiv 2610.27199): 8-iter model 116 ms at 384x576, 258 ms at 512x768, 758 ms at 768x1152; export failed at 960x1440. Nothing for Orin NX or PyTorch.

## Fewer frames + GPU donut search (2026-12-02, export only)
deploy/orin defaults now 5 IR frames at 30 fps. Donut search (RANSAC scoring + ring templates, FFT) moved to the GPU in deploy/orin/tracer.py: 0.00 mm difference from the CPU version on all 13 recordings with FFS depth (d435/side_test nan in both: its known bad donut), trajectory 0.9-1.4 s -> 0.22-0.34 s.
PC live, 6 shots: capture 0.20 | median 0.02 | depth 0.41 | trajectory 0.25-0.28 | total 0.9 s (was 3.4). Still-scene shot to shot: rod median 0.5 mm, worst 2.5; tail end <= 6 mm.
Frames vs 30-frame median (6 windows each): 5 and 1 frames differ on the rod by median 0.1-0.5 mm (d405/comp_side 1.7/2.5; d405 comp/helix/helix_take2 0.9-1.3). STL error d435/comp 2.5 (30f) 2.4 (5f) 2.4 (1f) mm mean; d405/comp 1.7 / 2.0 / 2.4. d435/tilt_test: 30f trace only 125 mm, 5f/1f about 275 mm (known bad recording).
Earlier "p95 up to 8 mm" for fewer frames mostly came from the 7.5 cm tail: its end moves median 4 mm, worst 17-19 mm, because its direction comes from the last ~12 mm of centerline. Not changed.
D435 fps: 1280x720 max 30; 848x480 and below 60/90.
scripts/live.py and scripts/a4.py are unchanged (slow CPU path).

## Frame count and tip fit chosen (2026-12-02, export only)
deploy/orin defaults: 3 IR frames at 30 fps; extension direction = line fitted to the last 25 mm of centerline (TIP_FIT), started on that line (was: last ~12 mm).
Frames, D435 recordings (6), shot-to-shot on rod p95 mean/worst mm: 1: 1.16/2.06, 2: 1.04/1.90, 3: 1.04/1.81, 5: 0.86/1.50, 10: 0.84/1.35, 15: 0.79/1.45. All 12 recordings worst p95: 1: 12.0, 3: 5.2, 5: 6.0. STL mean error d435/comp flat 2.42-2.48 for any N; d405/comp 2.4 (1f) -> 1.7 (30f); comp_side 4.9 -> 3.3.
Tip fit (30 simulated scenes with known tips + 12 real recordings, miss at end of the 52 mm extension, mm): old 12 mm: sim 7.3 mean / 15.5 p90, real shot-to-shot 5.3. 20 mm: 4.0/7.2, 3.1. 25 mm: 3.9/7.3, 2.7. 30 mm: 4.3/8.7, 2.6. 40: 6.0/13.4, 2.3. 50: 9.0/20.4, 2.4. Adaptive "longest straight stretch" (tol 0.8-1.8 mm): sim 4.7-6.2, real 3.1-3.9, no better. STL rod's straight top end is 21-24 mm.
Correction: with the tape-roll spec the extension is 52 mm (0.75 x outer_d), not 7.5 cm (that is the rule donut).
Live check with the new defaults: capture 104-119 ms, depth 0.40 s; camera was pointing at the ceiling, so 'no donut found' (also with 30 frames) -- not yet checked live on a rod.
TensorRT: NOT used; plain PyTorch fp16. This PC has /usr/local/bin/trtexec and onnx installed, no tensorrt python package in the ffs venv; export not tried.

## Output columns (2026-12-02, export only)
deploy/orin/rod.py prints `x y z tx ty tz`: D435 left-IR frame, RDF (x right, y down, z forward, right-handed), metres; t = unit tangent base -> tip (tracer ring axis interpolated to the 1 cm points). A `# frame=...` line states this. "Down" is image down, not gravity. Saved run: outputs/waypoints/live_20261202_xyz_tangent.txt (tangents computed from its 1 cm points).
TensorRT trial: ONNX export of FFS at 736x1280 OK (outputs/trt/, scratch export script); engine build ran > 10 min, rerun in background.

## Further speed-ups measured (2026-12-02, 6 D435 recordings, GPU 1, while a TensorRT build was running)
Baseline full 1280x720, max_disp 256: depth 0.36 s, trajectory 0.33 s.
Crop around rod+donut (+150 px, +250 px left; 416-1024 x 384-640): depth 0.13, trajectory 0.14; rod diff median 0.45, p95 1.0, worst 1.2 mm; 0/6 fails. The box came from the full-image answer (not available live without a fixed region or a first pass).
max_disp 192: depth 0.31, 1/6 fails. max_disp 128: depth 0.27, 2/6 fails, one of them a CRASH (LinAlgError in tip_line, 2-point or non-finite trace). crop+128: 0.09, 1/6 fails. Lowering max_disp not recommended.
Fixed in deploy/orin/tracer.py: a broken trace now raises RuntimeError (shot prints FAILED, live loop keeps running).

## TensorRT trial result (2026-12-02, RTX 2080, TensorRT 10.14.1) -- NOT wired into the pipeline
outputs/trt/: export_onnx.py (repo's single-ONNX recipe + memory-light cost volume, dynamo=False, 736x1280, max_disp 256, 8 iters; 7 s), ffs_736x1280.onnx (136 MB), ffs_736x1280_fp16.engine (42 MB; `trtexec --fp16`, build 1080 s), trt_cmp.py (needs scratch truth.pkl).
Engine latency 208.5 ms + 3.6 ms transfers vs about 395 ms PyTorch depth step. Engine GPU memory about 2.8 GB.
Against PyTorch fp16, 3-frame median: D435 (6 recordings) rod diff median 0.20-0.59 mm, max <= 3.3 mm, tail end <= 5.9 mm; d435/comp model error 2.38 -> 2.31. D405: comp trajectory FAILS with the engine; comp_side rod diff 1.7 median / 9.1 max, model error 3.76 -> 4.97. Cause not investigated. Depth p99 differences within 1 m are large (19-235 mm) though medians are 0.1-0.5 mm on D435.
Running it live needs TensorRT Python bindings: system has them only for /usr/bin/python3 (3.12, no torch/scipy); the ffs venv (3.10) has none. Engines are specific to GPU + TensorRT version: on a Jetson the engine must be built on the board.

## Helix output and the comp-rod dimple (2026-12-02; nothing changed in the pipeline)
outputs/waypoints/helix_d435_xyz_tangent.{txt,png} + helix_d435_on_image.png: d435/helix saved capture, current export, 32 points; trace follows the rod in the IR image.
The live rod is the comp (STL) rod: rigid 2D fit of STL to the 4 mm trace of data/runs/20261202_193332, median 0.24 mm (fit is to the trace itself: shape agreement only). outputs/waypoints/comp_dimple.png.
Dimple (STL height ~45-68 mm, heading peaks 49 deg then reverses): 4 mm trace within 0.4 mm; output polyline max miss dimple / whole rod: 10 mm spacing 0.9 / 1.2, 7.5 mm 0.7 / 0.9, 5 mm 0.5 / 0.8. Tangent (+-12 mm window) off by up to 12 deg there. +-4 mm window: 5.5 deg at dimple but worse overall (sim p95 5.5 -> 6.0, vs 3D model p95 15.6 -> 20.6, shot-to-shot p95 7.8 -> 12.1 deg) -> kept +-12 mm.
User (2026-12-02): "maybe this is fine", testing whether the robot can track 1 cm points.

## 3 cm spacing (2026-12-02)
Max miss mm (comp live vs fitted STL | helix vs own 4 mm trace), straight lines / cubic Hermite using the tangents: 1 cm 1.2/0.7 | 1.3/1.0; 2 cm 2.6/1.4 | 2.9/2.0; 3 cm 4.8/2.5 | 4.7/2.0. Tangent turns up to 22 / 40 / 51 deg between points (helix). Files: outputs/waypoints/helix_d435_xyz_tangent_{10mm,30mm}.txt, spacing_1cm_vs_3cm.png.

## Live helix run (2026-12-02, camera rolled ~90 deg)
deploy/orin/rod.py --save, 3 shots: 32 points each, rod 249 mm along the curve + 52 mm extension, radius 4.7 mm, z 0.33-0.37 m. Shot to shot on the rod median 0.14, worst 0.6 mm; end point <= 0.9 mm. Latency capture 0.11 + median 0.01 + depth 0.40 + trajectory 0.29-0.33 = 0.82-0.84 s. Trace follows the rod on the IR image.
Files: outputs/waypoints/helix_live_xyz_tangent.{txt,png} (3rd shot), helix_live_on_image.png; raw in deploy/orin/runs/20261202_2132{58,59}, 213300.

## Helix frames: normal choice (2026-12-02)
User asked why the normal "changes completely". The first frames file used a rotation-minimising (no-spin) normal: over the helix it accumulated 118 deg of twist about the rod relative to a fixed reference (first vs last normal 118 deg apart). Replaced with scripts/add_frames.py: normal = perpendicular to tangent closest to a fixed reference (default camera forward): max 50 deg from reference (unavoidable: tangent is 40..126 deg from it), first vs last 8 deg, largest step 19 deg. Files outputs/waypoints/helix_live_xyz_frames.txt (new), helix_live_xyz_frames_nospin.txt (old), helix_normals.png. rod.py still prints only x y z tangent.

## Normals in all outputs (2026-12-02)
User chose: normal = perpendicular to tangent with the largest positive component along a reference (default camera forward 0 0 1). Rule in deploy/orin/frames.py, used by deploy/orin/rod.py, scripts/live.py, scripts/add_frames.py (all have --ref).
Columns everywhere: x y z | tx ty tz | nx ny nz | bx by bz (b = t x n). NOTE: first 6 as before; the earlier helix_live_xyz_frames.txt had order n b t -- regenerated in the new order.
Rod within ~11 deg of --ref -> shot FAILED. Unverified Frenet-normal script moved out to scratch. a3_roi/a4 trajectory.csv unchanged.

## Public repository "Robot-Arm Wire Loop Game" (2026-12-03)
History split into topic commits on main; TensorRT experiment on branch experiment/tensorrt. Weights are not in git: deploy/orin/fetch_weights.sh downloads the same file (sha256 7aee8594...) from huggingface nvidia/c-fast-foundationstereo, pinned revision (headers checked; the download itself not run yet).
deploy/orin/sample/ replaced by examples/{helix_rolled,comp,line}; `rod.py --check` runs all three (PC: PASS, 0.1 mm). The person in the comp scene is pixelated; that moved its extension points by up to 2.4 mm against the unblurred run (first, wider blur box: 6 mm).
