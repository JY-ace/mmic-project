#!/usr/bin/env python3
"""Isolated CLI script to steadily unload Robodyno arm torque and disable motors."""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Sequence

DEFAULT_IDS = (0x10, 0x11, 0x12, 0x13, 0x14, 0x15)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Steadily reduce Robodyno motor holding torque to zero, then disable."
    )
    parser.add_argument("--channel", default=None, help="SocketCAN channel (default: robodyno default)")
    parser.add_argument(
        "--ids",
        nargs="+",
        type=lambda x: int(x, 0),
        default=list(DEFAULT_IDS),
        help="Motor CAN IDs in order from base to end (default: 0x10..0x15)",
    )
    parser.add_argument("--duration", type=float, default=2.0, help="Torque ramp duration in seconds (default: 2.0)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Disable once all |torque| <= threshold in Nm (default: 0.1)",
    )
    parser.add_argument("--rate", type=float, default=50.0, help="Control loop rate in Hz (default: 50.0)")
    parser.add_argument(
        "--settle-timeout",
        type=float,
        default=1.0,
        help="Extra seconds to wait at 0 Nm if torque is still above threshold (default: 1.0)",
    )
    parser.add_argument("--timeout", type=float, default=0.2, help="CAN feedback timeout in seconds (default: 0.2)")
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if not args.ids:
        raise ValueError("--ids must not be empty")
    if not math.isfinite(args.duration) or args.duration < 0:
        raise ValueError("--duration must be >= 0")
    if not math.isfinite(args.threshold) or args.threshold < 0:
        raise ValueError("--threshold must be >= 0")
    if not math.isfinite(args.rate) or args.rate <= 0:
        raise ValueError("--rate must be > 0")
    if not math.isfinite(args.settle_timeout) or args.settle_timeout < 0:
        raise ValueError("--settle-timeout must be >= 0")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout must be > 0")


def _read_torques(motors: Sequence, joint_ids: Sequence[int], timeout: float) -> list[float]:
    torques: list[float] = []
    for mid, motor in zip(joint_ids, motors):
        fb = motor.get_feedback(timeout=timeout)
        if fb is None or len(fb) != 3 or not math.isfinite(fb[2]):
            raise RuntimeError(f"Failed to read valid feedback from motor {hex(mid)}")
        torques.append(float(fb[2]))
    return torques


def _within_threshold(torques: Sequence[float], threshold: float) -> bool:
    return all(abs(t) <= threshold for t in torques)


def _format_torques(torques: Sequence[float]) -> str:
    return "[" + ", ".join(f"{t:+.3f}" for t in torques) + "] Nm"


def save_unload(
    can_channel: str | None,
    joint_ids: Sequence[int],
    duration_s: float,
    torque_threshold: float,
    rate_hz: float,
    settle_timeout_s: float,
    read_timeout_s: float,
) -> int:
    from robodyno.components.can_bus.motor import Motor
    from robodyno.interfaces import CanBus

    can = CanBus(can_channel) if can_channel is not None else CanBus()
    motors = [Motor(can, mid) for mid in joint_ids]

    try:
        torques = _read_torques(motors, joint_ids, read_timeout_s)
        print(f"Initial torques: {_format_torques(torques)}")

        if _within_threshold(torques, torque_threshold):
            for motor in motors:
                motor.disable()
            print(f"Torques already <= {torque_threshold:.3f} Nm; motors disabled.")
            return 0

        start_torques = list(torques)
        for motor in motors:
            motor.torque_mode()

        if duration_s == 0:
            for motor in motors:
                motor.set_torque(0.0)
            torques = _read_torques(motors, joint_ids, read_timeout_s)
        else:
            n_steps = max(1, int(round(duration_s * rate_hz)))
            dt = duration_s / n_steps
            for step_idx in range(1, n_steps + 1):
                alpha = 0.5 * (1.0 - math.cos(math.pi * step_idx / n_steps))
                scale = 1.0 - alpha
                for motor, t0 in zip(motors, start_torques):
                    motor.set_torque(t0 * scale)
                torques = _read_torques(motors, joint_ids, read_timeout_s)
                if _within_threshold(torques, torque_threshold):
                    break
                if dt > 0:
                    time.sleep(dt)

        if not _within_threshold(torques, torque_threshold) and settle_timeout_s > 0:
            for motor in motors:
                motor.set_torque(0.0)
            poll_dt = 1.0 / rate_hz
            deadline = time.monotonic() + settle_timeout_s
            while time.monotonic() < deadline:
                time.sleep(min(poll_dt, max(0.0, deadline - time.monotonic())))
                torques = _read_torques(motors, joint_ids, read_timeout_s)
                if _within_threshold(torques, torque_threshold):
                    break

        for motor in motors:
            motor.disable()

        print(f"Final torques:   {_format_torques(torques)}")
        if not _within_threshold(torques, torque_threshold):
            print(
                f"Warning: max |torque| ({max(abs(t) for t in torques):.3f} Nm) still above "
                f"threshold ({torque_threshold:.3f} Nm); motors disabled.",
                file=sys.stderr,
            )
        else:
            print("Torque below threshold; motors disabled safely.")
        return 0
    finally:
        can.disconnect()


def main() -> int:
    args = _parse_args()
    _validate_args(args)
    return save_unload(
        can_channel=args.channel,
        joint_ids=args.ids,
        duration_s=args.duration,
        torque_threshold=args.threshold,
        rate_hz=args.rate,
        settle_timeout_s=args.settle_timeout,
        read_timeout_s=args.timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
