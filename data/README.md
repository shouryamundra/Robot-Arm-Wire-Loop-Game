# Data

All recordings are RealSense captures of a static scene (30 frames, 1280x720, 15 fps) of the lab squiggle with a yellow tape-roll donut at its base.
`manifest.json` lists every recording (camera, rod, whether `ffs_depth_m.npy` exists, a note). Files are HARD LINKS to the originals under `/home/aruw/Documents/robot_data/` (no extra disk used; edits propagate; do not delete the originals if you want the data to stay).

| Folder | Content |
|---|---|
| `recordings/{d435,d405}/{helix,comp,line}/` (+`d405/helix_take2`) | Main set, camera upright, front view. `comp` = the rod that matches `resources/stl/00_half_scale_original_base_rod.stl` (the competition-like zig-zag); `line` = straight rod; `helix` = a different bent rod with NO STL |
| `recordings_side/d405/{side_test,comp_side}` | D405, camera to the side of the rod (checks the missing-back-surface problem) |
| `recordings_side/d435/tilt_test2` | D435 rolled ~90 deg (good). `tilt_test` (moving camera) and `side_test` (aimed at the ceiling) are unusable |
| `legacy_captures/` | Older captures from the arceus robot and earlier experiments (different formats, kept for reference) |

Per-recording files: `depth_NNN.png` (30 camera depth frames; D435 mm in the left-IR frame, D405 0.1 mm), `color_NNN.png`, `ir_left_NNN.png`, `ir_right_NNN.png`, `depth_color_NNN.png` (D435 depth aligned to colour), `*_median.png` of each,
`cam.npz` (`K_ir_left, K_color, baseline, depth_scale, R_ir_to_color, t_ir_to_color`), `info.json`, `ffs_depth_m.npy` and `ffs_disparity_px.npy` (Fast-FoundationStereo output).
Cameras: D435 (serial 831612073668, baseline ~50 mm, IR projector on, fx ~648), D405 (serial 218622272273, baseline ~18 mm, no projector, fx ~643). Record new data with `scripts/collect.py`, compute FFS depth with `scripts/run_ffs.py`.
Synthetic scenes (known truth) are rendered on the fly by `squiggle.sim`.
