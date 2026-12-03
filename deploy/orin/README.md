# Rod trajectory on a Jetson Orin (RealSense D435)

Prints the rod as points `x y z  tx ty tz  nx ny nz  bx by bz` (D435 left infrared frame, RDF: x right, y down, z forward, right-handed) plus how long each stage took.
`x y z` position in metres; `t` unit tangent from base to tip (the ring's axis); `n` normal, at right angles to `t` with the largest positive component along
`--ref` (default `0 0 1`, camera forward); `b = t x n`. As a rotation matrix with columns `[n b t]`, tool z is the ring's axis. Pick a `--ref` that crosses the
rod; if the rod runs almost along it the shot prints `FAILED` instead of letting the normal flip.
This folder is self-contained (about 70 MB, almost all model weights). **It has been run on a desktop PC (RTX 2080) only, never on a Jetson.**

The model weights (`weights/model.pth`, 71 MB) are not in git. `./fetch_weights.sh` downloads them from NVIDIA's Hugging Face page
(`nvidia/c-fast-foundationstereo`, pinned revision, checksum verified); `setup_orin.sh` runs it for you. For an Orin without internet, fetch them first and
package from the repository root: `tar czf deploy/rod_orin.tar.gz --exclude=__pycache__ --exclude=runs -C deploy orin`.

## On a PC with an NVIDIA GPU (instead of steps 1-3)
```bash
cd deploy/orin && python3 -m venv .venv && .venv/bin/pip install torch torchvision && .venv/bin/pip install -r requirements.txt && ./fetch_weights.sh
```

## 1. Copy it to the Orin (or `git clone` the repository there and use `deploy/orin/`)
```bash
scp rod_orin.tar.gz USER@ORIN_ADDRESS:~
```
```bash
ssh USER@ORIN_ADDRESS 'tar xzf rod_orin.tar.gz'
```

## 2. Install (once, on the Orin, JetPack 6.2, internet needed, allow ~3 GB free disk)
```bash
cd ~/orin && ./setup_orin.sh
```

## 3. Full power (once per boot)
Pick the highest power mode (MAXN) from the power menu or `sudo nvpmodel -m <id>` (ids differ per board, `sudo nvpmodel -q` shows the current one), then:
```bash
sudo jetson_clocks
```

## 4. Test and benchmark without a camera
```bash
cd ~/orin && .venv/bin/python rod.py --check
```
```bash
cd ~/orin && .venv/bin/python rod.py --bench 10
```
`--check` runs every scene in `examples/` and must print `PASS` for each (all points within 5 mm of the expected ones). `--bench` prints time per stage and
memory used. Each example folder has the infrared pair, `expected_xyz.txt` and two pictures of the expected result:

| Example | Scene |
|---|---|
| `helix_rolled` | live shot, helix rod, camera rolled about 90 degrees |
| `comp` | competition-like zig-zag rod (matches the STL in `resources/stl/`), camera upright; a person in the background is pixelated |
| `line` | straight rod, camera upright |

## 5. Run with the camera (USB 3 port and cable)
```bash
cd ~/orin && .venv/bin/python rod.py
```
Press Enter each time the robot has stopped. `--once` for a single shot. `--save` keeps images and points in `runs/`.
To read the points from another program: stdout holds only points and `#` timing lines, so `numpy.loadtxt` reads it directly.

If the camera is not found or permission is denied: install librealsense's udev rules (`99-realsense-libusb.rules`), or build librealsense from source with
`-DFORCE_RSUSB_BACKEND=true -DBUILD_PYTHON_BINDINGS=true` (see the librealsense Jetson install page).

## Speed settings
Defaults: 3 infrared frames at 30 fps, 1280x720, full-scale depth.
| frames | capture (frames+1)/30 | D435 recordings, shot to shot on the rod (95th percentile, mean of 6 / worst) |
|---|---|---|
| 1 | 0.07 s | 1.2 / 2.1 mm |
| 3 (default) | 0.13 s | 1.0 / 1.8 mm |
| 5 | 0.20 s | 0.9 / 1.5 mm |
| 15 | 0.53 s | 0.8 / 1.5 mm |

Including the D405 recordings, 1 frame had a worst case of 12 mm, 3 frames 5 mm.
`--scale 0.5`: depth 0.12 s instead of 0.40 s; less accurate (rod moved by median 1-4 mm), donut not found on 1 of 5 recordings.
At 1280x720 the D435 gives at most 30 fps; 60 and 90 fps exist only at 848x480 and below (not supported by this script, not tested).

## Extension past the tip
It runs 0.75 x outer donut diameter past the rod tip (52 mm for the tape roll), straight, along a line fitted to the last `TIP_FIT` = 25 mm of rod (`tracer.py`).
Compared with the old direction (last 12 mm), miss at the end of the extension: simulated rods 7.3 -> 3.9 mm mean (90th pct 15.5 -> 7.3); shot to shot on real
recordings 5.3 -> 2.7 mm mean. Fits of 40 mm or more were worse (they reach into the bend). The competition-like STL rod ends with about 21-24 mm of straight rod.

## PC reference (i7-8700K + RTX 2080, default settings, live)
capture 0.12 s | median 0.01 s | depth 0.40 s | trajectory 0.24-0.28 s | **total about 0.8 s**. GPU memory 2.5 GB used (about 3.2 GB reserved), process RAM 1.9 GB.
Capture and depth were timed live with these defaults; the trajectory figure is from the saved pair and from live shots with 5 frames.
Model load ~1.5 s plus camera start and warm-up ~6 s, once at launch.

## What is in here
`rod.py` camera, timing, output | `frames.py` the normal rule | `depth.py` depth from the infrared pair | `tracer.py` donut + rod (method a4) | `spec.json` donut sizes and search box
(edit for another donut) | `model/`, `weights/` Fast-FoundationStereo code and weights (the code is under NVIDIA's research-only licence, `model/LICENSE.txt`; the weights under the NVIDIA Open Model Agreement, `weights/README.md`) | `examples/` recorded scenes with their expected results.
