# Robot-Arm Wire Loop Game

A robot arm slides a ring off a bent rod it has never seen: a RealSense camera finds the ring and the rod, and the output is the path to follow.

## Try it
The self-contained live pipeline is in [`deploy/orin/`](deploy/orin/README.md) (Jetson Orin or a PC with an NVIDIA GPU). With its Python environment set up:
```bash
cd deploy/orin && ./fetch_weights.sh && .venv/bin/python rod.py --check
```
That runs three recorded scenes without a camera and compares the result with the expected points (pictures in `deploy/orin/examples/`).

| Example result: helix rod, camera rolled 90 degrees |
|---|
| ![helix example](deploy/orin/examples/helix_rolled/result_on_image.png) |

The depth model is NVIDIA's Fast-FoundationStereo. Its code in `deploy/orin/model/` is under NVIDIA's licence, for non-commercial research use only
(`deploy/orin/model/LICENSE.txt`); the weights are downloaded from NVIDIA and are not stored here.
A TensorRT experiment is on the `experiment/tensorrt` branch.

## Background
ARC Championship Season 2, Objective C (see `docs/RULES.md`): a donut (OD 100 / ID 50 / 25 mm) sits around the base of a 456 mm zig-zag pole of **unknown shape**; the Engineer must slide it off.
**Input:** RealSense (D435 / D405) stereo images -> depth (Fast-FoundationStereo). **Output:** a camera-frame trajectory of donut poses (centre + axis) that slides the donut up and past the free end, open loop, with clearance.
**No rod model, ever.** The rod STL exists only as ground truth for scoring (`resources/stl/`, `src/squiggle/eval/stl_truth.py`).

## Development quick start
The recordings these commands use are not in the repository (only the examples above are).
```bash
make setup                     # uv sync: numpy, scipy, opencv, pytest   (GPU stereo: uv sync --extra ffs ; capture: --extra realsense)
uv run squiggle list           # 18 approaches (16 deployable + 2 STL oracles) and the recordings
uv run squiggle run data/recordings/d405/comp a3-colourfree      # overlay PNG, centreline npz, trajectory CSV in outputs/run/
uv run squiggle bench synth    # all approaches on rendered shapes with exact truth   -> outputs/bench/synth.md
uv run squiggle bench real     # all approaches on all recordings (no truth: agreement, feasibility, time)
uv run squiggle bench truth    # scored against the rod STL on the recordings of the matching rod (scoring only)
make test
```
Python API: `from squiggle import APPROACHES, ObjectSpec, load_recording`; `res = APPROACHES["a3-colourfree"].run(load_recording(path), ObjectSpec.lab_tape_roll())` gives `res.donut`, `res.centerline`, `res.trajectory`.

## Layout
```
src/squiggle/
  types.py            Camera, Observation, ObjectSpec (rule / lab sizes), BaseFrame, DonutPose, Centerline, Trajectory
  registry.py         three plug-in registries: LOCATORS, ESTIMATORS, PLANNERS
  pipeline.py         Approach = locator | estimator | planner  ->  Result
  approaches.py       the catalogue (one line per approach)
  donut/              locators: colour, size (colour-free), given
  centerline/         estimators: slice (approach 1), geodesic / geodesic_wide (2, 3), legacy:* adapters (12 + 2 oracle)
  trajectory/         planner: ring (slide poses + clearance), CSV export
  io/ stereo/ sim/    recording loader, Fast-FoundationStereo wrapper, synthetic scene renderer with truth
  eval/               metrics, benchmark, stl_truth (SCORING ONLY)
  _legacy/            vendored ring_on_tube library (numpy/scipy), see docs/DEVELOPING.md
data/                 manifest.json (recordings are not in git)      resources/   stl (truth only)
deploy/orin/          self-contained live pipeline and examples
docs/                 ARCHITECTURE, APPROACHES, DEVELOPING, RULES, CHANGELOG, STATUS
third_party/          where Fast-FoundationStereo goes for the older scripts (not in git)
tests/                pytest (core, regression vs original scripts, no-STL proof, synthetic ground truth)
scripts/              collect.py (record), run_ffs.py (stereo depth)
```
Start reading at `docs/ARCHITECTURE.md`, then `docs/APPROACHES.md`; the latest measurements are in `docs/STATUS.md`.
