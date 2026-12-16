#!/usr/bin/env python3
"""Simple curses TUI for jogging Robodyno arm joints and saving zero to flash.

"Save zero" writes the *absolute* zero (``init_abs_pos(0)`` + ``save()``), which
survives a power cycle; the ``abs`` column shows that position, and it is what
``RobodynoArmController`` uses by default. Jogging still steps the *incremental*
position (``get_pos`` / ``set_pos``, the ``inc`` column), which restarts from the
motor shaft's single-turn angle on every power-up and is only meaningful within
one powered session.
"""

from __future__ import annotations

import argparse
import curses
import math
import time
from typing import Sequence

DEFAULT_IDS = (0x10, 0x11, 0x12, 0x13, 0x14, 0x15)
STEP_SIZES = (0.005, 0.01, 0.05, 0.1, 0.2)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TUI zero-calibration tool for Robodyno arm")
    parser.add_argument("--channel", default=None, help="SocketCAN channel (default: robodyno default)")
    parser.add_argument(
        "--ids",
        nargs="+",
        type=lambda x: int(x, 0),
        default=list(DEFAULT_IDS),
        help="Motor CAN IDs in order from base to end (default: 0x10..0x15)",
    )
    parser.add_argument("--bandwidth", type=float, default=20.0, help="Position filter bandwidth in Hz")
    return parser.parse_args()


def _connect_motors(can_channel: str | None, joint_ids: Sequence[int], bandwidth: float):
    from robodyno.components.can_bus.motor import Motor
    from robodyno.interfaces import CanBus

    can = CanBus(can_channel) if can_channel is not None else CanBus()
    motors = [Motor(can, mid) for mid in joint_ids]
    for m in motors:
        m.position_filter_mode(bandwidth)
    return can, motors


def _read_positions(motors) -> list[float]:
    """Incremental positions (rad), used for jogging targets."""
    positions: list[float] = []
    for m in motors:
        pos = m.get_pos(timeout=0.15)
        positions.append(float(pos) if pos is not None and math.isfinite(pos) else math.nan)
    return positions


def _read_abs_positions(motors) -> list[float]:
    """Absolute positions (rad): the frame whose zero "save zero" writes to flash."""
    positions: list[float] = []
    for m in motors:
        pos = m.get_abs_pos(timeout=0.15)
        positions.append(float(pos) if pos is not None and math.isfinite(pos) else math.nan)
    return positions


def _save_zero_to_flash(can, motors, joint_ids: Sequence[int], indices: Sequence[int], bandwidth: float):
    from robodyno.components.can_bus.motor import Motor

    for idx in indices:
        motors[idx].init_abs_pos(0.0)
    time.sleep(1.0)
    for idx in indices:
        motors[idx].save()
    time.sleep(1.5)
    for idx in indices:
        motors[idx] = Motor(can, joint_ids[idx])
        motors[idx].position_filter_mode(bandwidth)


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
    can, motors = _connect_motors(args.channel, joint_ids, args.bandwidth)
    enabled = False
    selected = 0
    step_idx = 2  # 0.05 rad
    status_msg = "Connected (motors DISABLED). Press 'e' to enable or align manually."
    targets = _read_positions(motors)

    try:
        while True:
            positions = _read_positions(motors)
            abs_positions = _read_abs_positions(motors)
            for i, p in enumerate(positions):
                if math.isnan(targets[i]) and math.isfinite(p):
                    targets[i] = p

            stdscr.erase()
            h, w = stdscr.getmaxyx()

            header = f"Robodyno Zero Calibration TUI | State: {'ENABLED' if enabled else 'DISABLED'} | Step: {STEP_SIZES[step_idx]:.3f} rad"
            stdscr.addnstr(0, 0, header, w - 1, curses.A_BOLD)
            stdscr.addnstr(1, 0, "-" * min(78, w - 1), w - 1)

            for i, mid in enumerate(joint_ids):
                pos = positions[i]
                abs_pos = abs_positions[i]
                tgt = targets[i]
                abs_str = (
                    f"abs {abs_pos:+8.4f} rad ({math.degrees(abs_pos):+8.2f} deg)"
                    if math.isfinite(abs_pos)
                    else "abs      TIMEOUT"
                )
                pos_str = f"inc {pos:+8.4f}" if math.isfinite(pos) else "inc  TIMEOUT"
                tgt_str = f"tgt={tgt:+8.4f}" if math.isfinite(tgt) else "tgt=   N/A"
                line = f"{'>' if i == selected else ' '} j{i+1} ({hex(mid)}): {abs_str} | {pos_str} | {tgt_str}"
                attr = curses.A_REVERSE if i == selected else curses.A_NORMAL
                if 3 + i < h - 5:
                    stdscr.addnstr(3 + i, 0, line, w - 1, attr)

            help_row = 3 + len(joint_ids) + 1
            controls = [
                "Controls:",
                "  Up/Down (w/s) : select joint     Left/Right (a/d) : jog -/+ step",
                "  [ / ]         : step size        e / x              : enable / disable all",
                "  z / Z         : save zero -> flash (selected / ALL)   c: clear errors   q: quit",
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
                cur = _read_positions(motors)
                for i, m in enumerate(motors):
                    m.position_filter_mode(args.bandwidth)
                    if math.isfinite(cur[i]):
                        targets[i] = cur[i]
                        m.set_pos(cur[i])
                    m.enable()
                enabled = True
                status_msg = "All joints ENABLED (holding current pose)."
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
                base = targets[selected] if math.isfinite(targets[selected]) else positions[selected]
                if not math.isfinite(base):
                    status_msg = f"Cannot jog j{selected+1}: position read failed."
                    continue
                new_target = base + sign * STEP_SIZES[step_idx]
                targets[selected] = new_target
                motors[selected].set_pos(new_target)
                status_msg = f"j{selected+1} ({hex(joint_ids[selected])}) -> {new_target:+.4f} rad"
            elif ch == ord("z"):
                mid = joint_ids[selected]
                if _confirm(stdscr, f"Save j{selected+1} ({hex(mid)}) current pos as 0 to FLASH?"):
                    status_msg = f"Saving j{selected+1} ({hex(mid)}) zero to flash..."
                    stdscr.addnstr(h - 1, 0, f"Status: {status_msg}", w - 1, curses.A_BOLD)
                    stdscr.refresh()
                    _save_zero_to_flash(can, motors, joint_ids, [selected], args.bandwidth)
                    enabled = False
                    targets = _read_positions(motors)
                    status_msg = f"Saved j{selected+1} ({hex(mid)}) zero to flash & rebooted (DISABLED)."
                else:
                    status_msg = "Zero save cancelled."
            elif ch == ord("Z"):
                if _confirm(stdscr, "Save ALL joints current pos as 0 to FLASH?"):
                    status_msg = "Saving ALL joints zero to flash..."
                    stdscr.addnstr(h - 1, 0, f"Status: {status_msg}", w - 1, curses.A_BOLD)
                    stdscr.refresh()
                    _save_zero_to_flash(can, motors, joint_ids, list(range(len(joint_ids))), args.bandwidth)
                    enabled = False
                    targets = _read_positions(motors)
                    status_msg = "Saved ALL joints zero to flash & rebooted (DISABLED)."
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
