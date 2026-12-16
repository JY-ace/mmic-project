#!/usr/bin/env python3
"""Simple curses TUI for jogging Robodyno arm joints using abs_pos and saving zero offsets to ~/calibration.yaml."""

from __future__ import annotations

import argparse
import curses
import math
from pathlib import Path
import time
from typing import Sequence

DEFAULT_IDS = (0x10, 0x11, 0x12, 0x13, 0x14, 0x15)
STEP_SIZES = (0.005, 0.01, 0.05, 0.1, 0.2)
DEFAULT_OUTPUT = Path.home() / "calibration.yaml"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TUI zero-calibration tool for Robodyno arm (always uses abs_pos, saves to ~/calibration.yaml)"
    )
    parser.add_argument("--channel", default=None, help="SocketCAN channel (default: robodyno default)")
    parser.add_argument(
        "--ids",
        nargs="+",
        type=lambda x: int(x, 0),
        default=list(DEFAULT_IDS),
        help="Motor CAN IDs in order from base to end (default: 0x10..0x15)",
    )
    parser.add_argument("--bandwidth", type=float, default=20.0, help="Position filter bandwidth in Hz")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to calibration YAML file (default: ~/calibration.yaml)",
    )
    return parser.parse_args()


def _connect_motors(can_channel: str | None, joint_ids: Sequence[int], bandwidth: float):
    from robodyno.components.can_bus.motor import Motor
    from robodyno.interfaces import CanBus

    can = CanBus(can_channel) if can_channel is not None else CanBus()
    motors = [Motor(can, mid) for mid in joint_ids]
    for m in motors:
        m.position_filter_mode(bandwidth)
    return can, motors


def _read_abs_positions(motors) -> list[float]:
    abs_positions: list[float] = []
    for m in motors:
        pos = m.get_abs_pos(timeout=0.15)
        abs_positions.append(float(pos) if pos is not None and math.isfinite(pos) else math.nan)
    return abs_positions


def _load_calibration_yaml(path: Path, joint_ids: Sequence[int]) -> list[float]:
    offsets = [0.0] * len(joint_ids)
    if not path.exists():
        return offsets
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return offsets

    in_zero = False
    parsed: list[float] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("zero_abs_pos:"):
            in_zero = True
            continue
        if in_zero:
            if line.startswith("-"):
                try:
                    parsed.append(float(line[1:].strip()))
                except ValueError:
                    pass
            else:
                in_zero = False
    if len(parsed) == len(joint_ids):
        return parsed
    return offsets


def _save_calibration_yaml(
    path: Path,
    can_channel: str | None,
    joint_ids: Sequence[int],
    offsets: Sequence[float],
) -> None:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Robodyno arm zero calibration (raw abs_pos in rad at physical zero pose)",
        f"channel: {can_channel or 'default'}",
        f"updated_at: {time.strftime('%Y-%m-%dT%H:%M:%S')}",
        "joint_ids:",
        *[f"  - {hex(mid)}" for mid in joint_ids],
        "zero_abs_pos:",
        *[f"  - {val:.6f}" for val in offsets],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _confirm(stdscr, prompt: str) -> bool:
    h, w = stdscr.getmaxyx()
    stdscr.move(h - 2, 0)
    stdscr.clrtoeol()
    stdscr.addnstr(h - 2, 0, f"{prompt} [y/N]: ", w - 1, curses.A_BOLD)
    stdscr.refresh()
    stdscr.nodelay(False)
    ch = stdscr.getch()
    stdscr.nodelay(True)
    return ch in (ord("y"), ord("Y"))


def _run_tui(stdscr, args: argparse.Namespace) -> None:
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(100)

    joint_ids = tuple(args.ids)
    out_path = args.output.expanduser()
    can, motors = _connect_motors(args.channel, joint_ids, args.bandwidth)
    enabled = False
    selected = 0
    step_idx = 2  # 0.05 rad
    offsets = _load_calibration_yaml(out_path, joint_ids)
    status_msg = f"Connected (DISABLED). Output: {out_path}"
    targets = _read_abs_positions(motors)

    try:
        while True:
            abs_positions = _read_abs_positions(motors)
            for i, p in enumerate(abs_positions):
                if math.isnan(targets[i]) and math.isfinite(p):
                    targets[i] = p

            stdscr.erase()
            h, w = stdscr.getmaxyx()

            header = (
                f"Robodyno abs_pos Zero Calibration | {'ENABLED' if enabled else 'DISABLED'} "
                f"| Step: {STEP_SIZES[step_idx]:.3f} rad | File: {out_path}"
            )
            stdscr.addnstr(0, 0, header, w - 1, curses.A_BOLD)
            stdscr.addnstr(1, 0, "-" * min(88, w - 1), w - 1)

            for i, mid in enumerate(joint_ids):
                apos = abs_positions[i]
                cal = apos - offsets[i] if math.isfinite(apos) else math.nan
                abs_str = f"abs={apos:+8.4f}" if math.isfinite(apos) else "abs= TIMEOUT"
                cal_str = f"cal={cal:+8.4f} ({math.degrees(cal):+7.2f} deg)" if math.isfinite(cal) else "cal=   N/A"
                off_str = f"off={offsets[i]:+8.4f}"
                line = f"{'>' if i == selected else ' '} j{i+1} ({hex(mid)}): {abs_str} | {cal_str} | {off_str}"
                attr = curses.A_REVERSE if i == selected else curses.A_NORMAL
                if 3 + i < h - 5:
                    stdscr.addnstr(3 + i, 0, line, w - 1, attr)

            help_row = 3 + len(joint_ids) + 1
            controls = [
                "Controls:",
                "  Up/Down (w/s) : select joint     Left/Right (a/d) : jog -/+ step (abs_pos)",
                "  [ / ]         : step size        e / x              : enable / disable all",
                "  z / Z         : save zero -> YAML (selected / ALL)    c: clear errors   q: quit",
            ]
            for offset, text in enumerate(controls):
                if help_row + offset < h - 2:
                    stdscr.addnstr(help_row + offset, 0, text, w - 1)

            stdscr.addnstr(h - 1, 0, f"Status: {status_msg}", w - 1, curses.A_BOLD)
            stdscr.refresh()

            ch = stdscr.getch()
            if ch == -1:
                continue

            if ch in (ord("q"), ord("Q")):
                break
            elif ch in (curses.KEY_UP, ord("w")):
                selected = (selected - 1) % len(joint_ids)
            elif ch in (curses.KEY_DOWN, ord("s")):
                selected = (selected + 1) % len(joint_ids)
            elif ch == ord("["):
                step_idx = max(0, step_idx - 1)
            elif ch == ord("]"):
                step_idx = min(len(STEP_SIZES) - 1, step_idx + 1)
            elif ch == ord("e"):
                cur = _read_abs_positions(motors)
                for i, m in enumerate(motors):
                    m.position_filter_mode(args.bandwidth)
                    if math.isfinite(cur[i]):
                        targets[i] = cur[i]
                        m.set_abs_pos(cur[i])
                    m.enable()
                enabled = True
                status_msg = "All joints ENABLED (holding current abs_pos)."
            elif ch == ord("x"):
                for m in motors:
                    m.disable()
                enabled = False
                status_msg = "All joints DISABLED."
            elif ch == ord("c"):
                for m in motors:
                    m.clear_errors()
                status_msg = "Cleared motor errors."
            elif ch in (curses.KEY_LEFT, ord("a"), curses.KEY_RIGHT, ord("d")):
                if not enabled:
                    status_msg = "Motors are DISABLED. Press 'e' first to jog."
                    continue
                sign = -1.0 if ch in (curses.KEY_LEFT, ord("a")) else 1.0
                base = targets[selected] if math.isfinite(targets[selected]) else abs_positions[selected]
                if not math.isfinite(base):
                    status_msg = f"Cannot jog j{selected+1}: abs_pos read failed."
                    continue
                new_target = base + sign * STEP_SIZES[step_idx]
                targets[selected] = new_target
                motors[selected].set_abs_pos(new_target)
                status_msg = f"j{selected+1} ({hex(joint_ids[selected])}) abs_pos -> {new_target:+.4f} rad"
            elif ch == ord("z"):
                mid = joint_ids[selected]
                cur = _read_abs_positions([motors[selected]])[0]
                if not math.isfinite(cur):
                    status_msg = f"Failed to read abs_pos for j{selected+1} ({hex(mid)})."
                    continue
                if _confirm(stdscr, f"Save j{selected+1} ({hex(mid)}) abs_pos={cur:+.4f} as 0 to {out_path}?"):
                    offsets[selected] = cur
                    _save_calibration_yaml(out_path, args.channel, joint_ids, offsets)
                    status_msg = f"Saved j{selected+1} ({hex(mid)}) offset={cur:+.4f} to {out_path}"
                else:
                    status_msg = "Zero save cancelled."
            elif ch == ord("Z"):
                cur = _read_abs_positions(motors)
                if any(not math.isfinite(v) for v in cur):
                    status_msg = "Failed to read abs_pos from all joints."
                    continue
                if _confirm(stdscr, f"Save ALL joints current abs_pos as 0 to {out_path}?"):
                    offsets = cur
                    _save_calibration_yaml(out_path, args.channel, joint_ids, offsets)
                    status_msg = f"Saved ALL {len(joint_ids)} offsets to {out_path}"
                else:
                    status_msg = "Zero save cancelled."
    finally:
        try:
            can.disconnect()
        except Exception:
            pass


def main() -> None:
    args = _parse_args()
    curses.wrapper(_run_tui, args)


if __name__ == "__main__":
    main()
