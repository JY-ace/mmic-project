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

## Robodyno zero

Each Robodyno motor reports two positions:

| | incremental (`get_feedback()[0]`, `set_pos`, `init_pos`) | absolute (`get_abs_pos`, `set_abs_pos`, `init_abs_pos`) |
|---|---|---|
| after power cycle | restarts from the motor shaft's single-turn angle (zero lost) | kept |

Calibrate once: run `python3 src/scripts/robodyno/calibrate_zero_tui.py` on the
arm PC, bring every joint to the physical zero pose (by hand while disabled, or
`e` + jog with `a`/`d` — the arm moves, keep the e-stop at hand), press `Z` to
save each joint's raw `abs_pos` to `~/calibration.yaml`, then `x`, `q`.

`RobodynoArmController` uses the absolute position by default
(`RobodynoArmConfig(position_source="absolute")`) and on `open()` loads those
offsets: joint angle = `abs_pos - zero_abs_pos`. Without the file it logs a
warning and uses offset 0. `zero_offsets=` overrides the file;
`position_source="incremental"` keeps the old behaviour.

Measured on the arm (2026-12-16, two power cycles, motors disabled): the absolute
position came back within 0.004 deg on J1-J4 and 0.33 deg on J5. J6 (reduction
~15.2) once came back shifted by exactly 8 motor turns (189.45 deg) when it was
powered off at -235.8 deg, and did not shift at -46 deg. Keep J6 within about
+/-90 deg of its zero when powering off.

## Layout

- `src/mmic_project/`: project Python package; simulation and sim-to-real code goes here.
- `src/scripts/smoke/`: reusable, standalone smoke checks, run directly by file path.
- `runs/`: one-time scripts and local experiments; ignored by Git and never tracked.
- `pyproject.toml`: dependencies and GPU indexes.
- `outputs/`, `run-logs/`, `checkpoints/`: ignored experiment artifacts.

Robot tasks, hardware adapters, and training algorithms can be added as the first
experiment is defined.
