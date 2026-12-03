# mmic-project

Genesis simulation and sim-to-real robotics experiments.

The Python 3.14 dependency setup follows `../srt2/infra/pyproject.toml` and
uses the upstream Genesis and Quadrants releases from PyPI. See the
[Genesis installation guide](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html).

## Setup

Install [uv](https://docs.astral.sh/uv/), then select the extra for the machine:

```sh
# AMD / Linux (ROCm 10.2; choose the extra for your GPU)
uv sync --extra rocm-gfx1100
uv sync --extra rocm-gfx1200

# NVIDIA (choose a CUDA wheel build)
uv sync --extra cuda130
uv sync --extra cuda132

# Apple Silicon (macOS 14+; PyTorch MPS / Genesis Metal)
uv sync --extra metal
```

Use one GPU extra at a time and keep the same extra on subsequent `uv run`
commands. `cuda` is an alias for `cuda130`. GPU drivers must support the selected
wheel build. `uv sync` without an extra uses the default PyPI PyTorch build;
this may include CUDA dependencies on Linux.
`uv.lock` is committed so machines share the same resolution. Add `--locked` to
`uv sync` and `uv run` to require that resolution without updating it.

## Smoke check

```sh
# Headless CPU physics check using the installed ROCm environment
uv run --extra rocm-gfx1100 python src/scripts/smoke/smoke.py

# Check the machine's GPU backend
uv run --extra rocm-gfx1100 python src/scripts/smoke/smoke.py --backend gpu
```

Substitute the GPU extra for your machine. The check drops a
small box onto a plane for 100 steps and verifies its resting height. The first
run compiles simulation kernels. It does not load robot assets or control hardware.

## Nyx rendering

To run the optional Nyx diagnostic, add the renderer packages explicitly:

```sh
uv run --extra cuda130 --with gs-nyx==0.1.8 --with gs-nyx-plugin==0.1.10 \
  python src/scripts/smoke/nyx_smoke.py
```

The headless check renders a falling red box with Nyx's FastPathTracer, verifies
CUDA RGB tensors, image brightness/contrast, frame changes, and final contact
height, and writes `initial.png`, `settled.png`, and `result.json` under
`outputs/nyx-smoke/`. It uses procedural geometry and a directional light, so no
external assets are needed. Nyx requires an NVIDIA GPU and driver 575 or newer;
see the [Nyx installation guide](https://genesis-embodied-ai.github.io/genesis-nyx/latest/user_guide/installation.html).

On `A843-2x4090`, run with `CUDA_VISIBLE_DEVICES=1` to align CUDA with Nyx's
selected physical GPU. See [the recorded render validation](docs/nyx-validation.md)
for the tested command and results.

## Depth sensing

Use Genesis's native `gs.sensors.DepthCamera` for metric depth alongside Nyx RGB.
It casts a batched pinhole ray grid against scene geometry. See the
[raycaster documentation](https://genesis-world.readthedocs.io/en/latest/user_guide/sensing/raycaster.html).

```sh
uv run --locked --extra cuda python src/scripts/smoke/depth_smoke.py
```

The check reads four CUDA depth images at 320×240, compares every pixel with
analytic box intersections, moves the foreground object 0.5 m, and verifies the
updated images and no-hit values. It saves raw measurements in `depth.npz`, a
preview in `depth-preview.png`, and checks in `result.json` under
`outputs/depth-camera/`. Native measurements are **along-ray ranges in meters**;
the NPZ also contains derived camera-axis depth with misses marked NaN.
This diagnostic uses the Genesis sensor independently of the Nyx RGB renderer.
See [the server validation](docs/depth-validation.md) for the command and measurements.

## Layout

- `src/mmic_project/`: project Python package; simulation and sim-to-real code goes here.
- `src/scripts/smoke/`: reusable, standalone smoke checks, run directly by file path.
- `runs/`: one-time scripts and local experiments; ignored by Git and never tracked.
- `pyproject.toml`: dependencies and GPU indexes.
- `outputs/`, `run-logs/`, `checkpoints/`: ignored experiment artifacts.

## QArm gripper viewer

The sole QArm model is the community version in `assets/qarm-community/`.
Open a Genesis window and repeatedly open/close the gripper:

```sh
uv run --extra rocm-gfx1100 python src/scripts/qarm/gripper_demo.py
```

Use the extra matching your existing environment. On Windows, a standalone
Python 3.12 environment can run the viewer without the project's GPU extras:

```powershell
uv run --no-project --python 3.12 --with genesis-world==1.4.4 python src/scripts/qarm/gripper_demo.py
```

The default uses CPU physics; add `--backend gpu` to select GPU physics.
Close the window or press Ctrl+C to stop. `--cycles 3` runs three cycles;
`--period 6` slows each open/close cycle to six seconds. For a headless check,
add `--headless --cycles 2`.

To record the same control loop as a close-up MP4, add
`--headless --cycles 2 --record outputs/gripper-open-close.mp4`.
Recording defaults to 960×720 at 25 FPS; `--fps` selects the requested rate.

One signed scalar drives four finger position targets using
`[-0.45, -0.35, +0.45, -0.35]` radians. The default endpoints are derived from
the intersection of all four URDF joint limits: the first joint to reach a limit
sets each endpoint. With the current ±0.9 rad limits this gives scalar range
[-2, +2], proximal targets ±0.9 rad, and distal targets ±0.7 rad.
Quintic ramps and endpoint dwells repeatedly sweep the full interval.
`--open` and `--closed` can select a smaller interval.

Self-collision is enabled, including collisions present at the neutral pose;
adjacent parent-child links remain excluded. Contact response may prevent the
measured joints from reaching their commanded limits. Recordings also save
JSON contact/motion statistics and an NPZ trajectory next to the MP4.
The first-pass mapping is uncalibrated. The viewer removes gravity, recomputes
placeholder inertias, and applies demo-only controller gains/force limits.
Genesis uses its default convex collision processing of the URDF meshes.
Arm joint PD gains are Kp=200 and Kd=90; finger gains remain Kp=2 and Kd=0.1.
The arm values adopt the numbers from the community `routine1.py` Cartesian
controller as joint-level demo settings, rather than reproducing that controller.
No hardware connection is used.

The earlier 0.1-to-0.9 sweep was validated on Linux with upstream Genesis 1.4.4
and CPU physics in both headless and viewer-window modes. The Windows launch
command is provided above; Windows execution has not been tested here. The
original dense STLs trigger Genesis's fallback URDF parser and mesh-inertia
warnings; unnamed materials are named in a temporary loader copy.

Robot tasks, hardware adapters, and training algorithms can be added as the first
experiment is defined.
