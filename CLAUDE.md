# mmic-project notes

## Known pitfalls / findings

- ★ **Robodyno zero "lost" after power cycle (2026-12-16)**
  - Symptom: zero set via `calibrate_zero_tui.py` seemed gone after motor power off/on.
  - Root cause: the TUI saved the *absolute* zero (`init_abs_pos(0)` + `save()`), but the TUI display and `RobodynoArmController` used the *incremental* position (`get_feedback()[0]` / `set_pos`), which restarts from the motor shaft's single-turn angle on every power-up.
  - Evidence (query-only reads, arm disabled, untouched): abs kept within 0.004 deg on J1-J4, 0.33 deg on J5 over two power cycles; incremental jumped 5-190 deg.
  - Fix: upstream TUI (2f46391) jogs in abs_pos and saves per-joint raw abs_pos at the zero pose to `~/calibration.yaml` (`zero_abs_pos:` list). Controller defaults to `position_source="absolute"` and loads that file on `open()`: joint = `get_abs_pos() - zero`, command = `set_abs_pos(q + zero)`. Missing file → warning + offset 0; bad file / joint_ids mismatch → `RobodynoIOError` before the bus opens. `enable()` commands hold-at-current-position before enabling in position modes.
  - Tests keep `$HOME` in a temp dir (autouse fixture) so a real `~/calibration.yaml` never leaks in; the calibration file in tests is written with the TUI's own `_save_calibration_yaml` to keep formats in sync.
  - Not yet verified on hardware: that `set_abs_pos` holds/tracks in `position_filter` mode (needs a motion test with someone at the e-stop).
- ★ **J6 abs can shift by whole motor turns**: powered off at -235.8 deg, came back at -46.355 deg (+189.45 deg = exactly 8 turns of the 15.203 reduction). At -46 deg it did not shift. Keep J6 within about +/-90 deg of zero at power-off. No software unwrap (decided 2026-12-16).

## Hardware

- Arm PC: Jetson (Ubuntu); CAN on `can0` (gs_usb / Robodyno dock, 1 Mbps), motors 0x10-0x15 (J1-J6), robodyno SDK 1.7.3, motor fw 2.1. J1-J4 reduction 65.5, J5-J6 reduction 15.203.
