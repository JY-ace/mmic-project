"""Pure-Python Robodyno arm hardware controller and RL environment wrapper.

Uses the ``robodyno`` CAN bus SDK directly (no ROS 2) and imports it lazily on
``open()`` so simulation, tests, and policy code can import this module without
hardware or the ``robodyno`` package installed.

Default joint IDs, limits, and initial pose follow the 6-DoF collaborative arm
configuration in ``CourseMaterial`` (``six_dof_collaborative_params.yaml``).

Joint positions use the motors' *absolute* position by default
(``position_source="absolute"``: ``get_abs_pos`` / ``set_abs_pos``), which survives
a power cycle. Joint angle = ``abs_pos - zero_offset``, where the per-joint zero
offsets are the raw ``abs_pos`` at the physical zero pose, saved by
``src/scripts/robodyno/calibrate_zero_tui.py`` to ``~/calibration.yaml`` (see
``load_zero_offsets``). The *incremental* position (``get_feedback()[0]`` /
``set_pos``) restarts from the motor shaft's single-turn angle on every power-up, so
a zero set on it is lost; select it only with ``position_source="incremental"``.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
from threading import RLock
import time
from typing import Callable, Protocol, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

logger = logging.getLogger(__name__)

DEFAULT_JOINT_NAMES: tuple[str, ...] = ("j1", "j2", "j3", "j4", "j5", "j6")
DEFAULT_JOINT_IDS: tuple[int, ...] = (0x10, 0x11, 0x12, 0x13, 0x14, 0x15)
DEFAULT_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-3.14159, 3.14159),
    (-2.09439, 2.09439),
    (-2.74889, 2.74889),
    (-2.82743, 2.82743),
    (-6.28318, 6.28318),
    (-6.28318, 6.28318),
)
DEFAULT_INITIAL_POSITION: tuple[float, ...] = (0.0, 0.0, 1.57, 0.0, 1.57, 0.0)

CONTROL_MODES = ("position", "position_filter", "position_track", "velocity", "torque")
POSITION_CONTROL_MODES = ("position", "position_filter", "position_track")
ACTION_MODES = ("position", "delta_position", "velocity", "torque")
POSITION_SOURCES = ("absolute", "incremental")
DEFAULT_CALIBRATION_PATH = "~/calibration.yaml"


def load_zero_offsets(
    path: str | Path = DEFAULT_CALIBRATION_PATH,
    joint_ids: Sequence[int] | None = None,
) -> tuple[float, ...]:
    """Read per-joint zero offsets (raw ``abs_pos`` in rad) from a calibration file.

    Parses the file written by ``calibrate_zero_tui.py`` (top-level ``joint_ids:``
    list of hex IDs and ``zero_abs_pos:`` list of floats); no YAML library needed.
    If ``joint_ids`` is given, the file's ``joint_ids`` (when present) and the number
    of offsets must match it.

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: The file is malformed or does not match ``joint_ids``.
    """
    p = Path(path).expanduser()
    lists: dict[str, list[str]] = {}
    current: str | None = None
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            if current is not None:
                lists[current].append(line[1:].strip())
            continue
        key, sep, value = line.partition(":")
        current = key.strip() if sep and not value.strip() else None
        if current is not None:
            lists[current] = []

    if "zero_abs_pos" not in lists:
        raise ValueError(f"{p}: missing 'zero_abs_pos' list")
    try:
        offsets = tuple(float(v) for v in lists["zero_abs_pos"])
        file_ids = tuple(int(v, 0) for v in lists.get("joint_ids", []))
    except ValueError as exc:
        raise ValueError(f"{p}: invalid number in calibration file: {exc}") from exc
    if not offsets or not all(math.isfinite(v) for v in offsets):
        raise ValueError(f"{p}: 'zero_abs_pos' must be a non-empty list of finite numbers")
    if joint_ids is not None:
        ids = tuple(joint_ids)
        if file_ids and file_ids != ids:
            raise ValueError(
                f"{p}: joint_ids {[hex(i) for i in file_ids]} do not match {[hex(i) for i in ids]}"
            )
        if len(offsets) != len(ids):
            raise ValueError(f"{p}: expected {len(ids)} zero offsets, got {len(offsets)}")
    return offsets


class RobodynoIOError(RuntimeError):
    """Connection, CAN bus I/O, or telemetry validation failed."""


class RobodynoActionError(RobodynoIOError):
    """Command validation or motor command delivery failed."""


class MotorHandle(Protocol):
    """Minimal motor interface expected from ``robodyno.components.can_bus.motor.Motor``."""

    def enable(self) -> None: ...
    def disable(self) -> None: ...
    def estop(self) -> None: ...
    def clear_errors(self) -> None: ...
    def position_mode(self) -> None: ...
    def position_filter_mode(self, bandwidth: float) -> None: ...
    def position_track_mode(self, vel: float, acc: float, dec: float) -> None: ...
    def velocity_mode(self) -> None: ...
    def torque_mode(self) -> None: ...
    def set_pos(self, pos: float, vel_ff: float = 0.0, torque_ff: float = 0.0) -> None: ...
    def set_abs_pos(self, pos: float, vel_ff: float = 0.0, torque_ff: float = 0.0) -> None: ...
    def set_vel(self, vel: float, torque_ff: float = 0.0) -> None: ...
    def set_torque(self, torque: float) -> None: ...
    def get_feedback(self, timeout: float | None = None) -> tuple[float, float, float] | None: ...
    def get_abs_pos(self, timeout: float | None = None) -> float | None: ...
    def get_temperature(self, timeout: float | None = None) -> float | None: ...


class CanBusHandle(Protocol):
    """Minimal CAN bus interface expected from ``robodyno.interfaces.CanBus``."""

    def disconnect(self) -> None: ...


def _default_transport_factory(
    joint_ids: tuple[int, ...],
    can_channel: str | None,
) -> tuple[CanBusHandle, list[MotorHandle]]:
    try:
        from robodyno.components.can_bus.motor import Motor
        from robodyno.interfaces import CanBus
    except ImportError as exc:
        raise RobodynoIOError(
            "robodyno SDK is required to connect to physical hardware"
        ) from exc

    can_bus = CanBus(can_channel) if can_channel is not None else CanBus()
    try:
        motors = [Motor(can_bus, motor_id) for motor_id in joint_ids]
    except Exception:
        try:
            can_bus.disconnect()
        except Exception:
            pass
        raise
    return can_bus, motors


def _validate_positive_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number > 0")


def _validate_non_negative_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0")


def _vector(value: ArrayLike, size: int, name: str) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (size,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite 1D array with shape ({size},)")
    return arr.copy()


def _snapshot(value: ArrayLike) -> NDArray[np.float64]:
    arr = np.array(value, dtype=np.float64, copy=True)
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class RobodynoArmConfig:
    """Configuration for a pure-Python Robodyno arm controller and RL env.

    ``position_source`` selects which motor position is the joint position for
    observations and position commands: ``"absolute"`` (default; kept across power
    cycles) or ``"incremental"`` (legacy; restarts from the motor shaft's single-turn
    angle on every power-up).

    With ``position_source="absolute"``, joint angle = ``abs_pos - zero_offset``.
    ``zero_offsets`` (rad, one per joint) wins if given; otherwise they are read from
    ``calibration_path`` on ``open()`` (default ``~/calibration.yaml``, written by
    ``calibrate_zero_tui.py``). If that file does not exist the offsets are 0 and a
    warning is logged; set ``calibration_path=None`` to use 0 silently. Offsets are
    ignored for ``"incremental"``.
    """

    joint_names: tuple[str, ...] = DEFAULT_JOINT_NAMES
    joint_ids: tuple[int, ...] = DEFAULT_JOINT_IDS
    joint_limits: tuple[tuple[float, float], ...] = DEFAULT_JOINT_LIMITS
    initial_position: tuple[float, ...] = DEFAULT_INITIAL_POSITION
    can_channel: str | None = None
    control_mode: str = "position_filter"
    action_mode: str = "position"
    position_source: str = "absolute"
    zero_offsets: tuple[float, ...] | None = None
    calibration_path: str | None = DEFAULT_CALIBRATION_PATH
    rate_hz: float = 50.0
    filter_bandwidth_hz: float = 20.0
    track_vel_limit: float = 1.5
    track_acc_limit: float = 20.0
    track_dec_limit: float = 20.0
    velocity_limit: float = 1.5
    torque_limit: float = 10.0
    action_scale: float = 0.1
    read_timeout_s: float = 0.2
    read_temperature: bool = False
    read_only: bool = False
    clip_actions: bool = True
    disable_on_close: bool = False
    max_episode_steps: int = 200

    def __post_init__(self) -> None:
        n = len(self.joint_ids)
        if n == 0:
            raise ValueError("joint_ids must not be empty")
        if len(self.joint_names) != n:
            raise ValueError("joint_names length must match joint_ids")
        if len(self.joint_limits) != n:
            raise ValueError("joint_limits length must match joint_ids")
        if len(self.initial_position) != n:
            raise ValueError("initial_position length must match joint_ids")
        for idx, motor_id in enumerate(self.joint_ids):
            if isinstance(motor_id, bool) or not isinstance(motor_id, int) or motor_id < 0:
                raise ValueError(f"joint_ids[{idx}] must be a non-negative integer")
        for name, (low, high) in zip(self.joint_names, self.joint_limits):
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError(f"Invalid joint limits for {name}: {(low, high)}")
        for name, pos, (low, high) in zip(self.joint_names, self.initial_position, self.joint_limits):
            if not math.isfinite(pos) or not (low <= pos <= high):
                raise ValueError(f"initial_position for {name} ({pos}) is outside limits {(low, high)}")
        if self.control_mode not in CONTROL_MODES:
            raise ValueError(f"control_mode must be one of {CONTROL_MODES}")
        if self.action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}")
        if self.position_source not in POSITION_SOURCES:
            raise ValueError(f"position_source must be one of {POSITION_SOURCES}")
        if self.zero_offsets is not None and (
            len(self.zero_offsets) != n or not all(math.isfinite(v) for v in self.zero_offsets)
        ):
            raise ValueError("zero_offsets must have one finite value per joint")
        if self.action_mode == "velocity" and self.control_mode != "velocity":
            raise ValueError("action_mode='velocity' requires control_mode='velocity'")
        if self.action_mode == "torque" and self.control_mode != "torque":
            raise ValueError("action_mode='torque' requires control_mode='torque'")
        if self.action_mode in ("position", "delta_position") and self.control_mode not in POSITION_CONTROL_MODES:
            raise ValueError(f"action_mode={self.action_mode!r} requires a position control_mode")

        _validate_positive_finite(self.rate_hz, "rate_hz")
        _validate_positive_finite(self.filter_bandwidth_hz, "filter_bandwidth_hz")
        _validate_positive_finite(self.track_vel_limit, "track_vel_limit")
        _validate_positive_finite(self.track_acc_limit, "track_acc_limit")
        _validate_positive_finite(self.track_dec_limit, "track_dec_limit")
        _validate_positive_finite(self.velocity_limit, "velocity_limit")
        _validate_positive_finite(self.torque_limit, "torque_limit")
        _validate_positive_finite(self.action_scale, "action_scale")
        _validate_positive_finite(self.read_timeout_s, "read_timeout_s")
        if isinstance(self.max_episode_steps, bool) or not isinstance(self.max_episode_steps, int) or self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be an integer >= 1")


@dataclass(frozen=True)
class RobodynoObservation:
    """Immutable snapshot of joint telemetry from the Robodyno CAN bus."""

    timestamp_s: float
    sequence: int
    joint_position: NDArray[np.float64]
    joint_velocity: NDArray[np.float64]
    joint_torque: NDArray[np.float64]
    motor_temperature: NDArray[np.float64] | None = None

    def as_vector(self) -> NDArray[np.float64]:
        """Return concatenated [position, velocity, torque] vector of shape (3 * dof,)."""
        return np.concatenate(
            [self.joint_position, self.joint_velocity, self.joint_torque]
        ).astype(np.float64, copy=False)


class RobodynoArmController:
    """Synchronous pure-Python CAN bus controller for a Robodyno robot arm."""

    def __init__(
        self,
        config: RobodynoArmConfig | None = None,
        *,
        transport_factory: Callable[
            [tuple[int, ...], str | None], tuple[CanBusHandle, list[MotorHandle]]
        ] | None = None,
    ) -> None:
        self.config = config or RobodynoArmConfig()
        self._transport_factory = transport_factory or _default_transport_factory
        self._lock = RLock()
        self._can_bus: CanBusHandle | None = None
        self._motors: list[MotorHandle] = []
        self._enabled = False
        self._sequence = 0
        self._zero_offsets = _snapshot(np.zeros(self.dof))

        limits = np.asarray(self.config.joint_limits, dtype=np.float64)
        self._q_min = _snapshot(limits[:, 0])
        self._q_max = _snapshot(limits[:, 1])

    @property
    def dof(self) -> int:
        return len(self.config.joint_ids)

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._can_bus is not None and len(self._motors) == self.dof

    @property
    def is_enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def joint_limits(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self._q_min, self._q_max

    @property
    def zero_offsets(self) -> NDArray[np.float64]:
        """Per-joint ``abs_pos`` at the joint zero (rad), as resolved by ``open()``."""
        return self._zero_offsets

    def __enter__(self) -> RobodynoArmController:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _resolve_zero_offsets(self) -> NDArray[np.float64]:
        cfg = self.config
        if cfg.position_source != "absolute":
            return np.zeros(self.dof)
        if cfg.zero_offsets is not None:
            return np.asarray(cfg.zero_offsets, dtype=np.float64)
        if cfg.calibration_path is None:
            return np.zeros(self.dof)
        try:
            offsets = load_zero_offsets(cfg.calibration_path, cfg.joint_ids)
        except FileNotFoundError:
            logger.warning(
                "No calibration file at %s; joint zero = motor absolute zero. "
                "Run src/scripts/robodyno/calibrate_zero_tui.py to calibrate.",
                cfg.calibration_path,
            )
            return np.zeros(self.dof)
        except ValueError as exc:
            raise RobodynoIOError(f"Invalid calibration file: {exc}") from exc
        logger.info("Loaded zero offsets from %s: %s", cfg.calibration_path, list(offsets))
        return np.asarray(offsets, dtype=np.float64)

    def open(self) -> RobodynoArmController:
        """Load zero offsets, connect to CAN bus, initialize motors, and configure control mode.

        Zero offsets are resolved first (see ``RobodynoArmConfig``) so an invalid
        calibration file raises ``RobodynoIOError`` before the CAN bus is opened.
        """
        with self._lock:
            if self.is_open:
                return self
            self._zero_offsets = _snapshot(self._resolve_zero_offsets())
            try:
                can_bus, motors = self._transport_factory(
                    self.config.joint_ids, self.config.can_channel
                )
            except RobodynoIOError:
                raise
            except Exception as exc:
                raise RobodynoIOError(f"Failed to open Robodyno CAN transport: {exc}") from exc

            if len(motors) != self.dof:
                try:
                    can_bus.disconnect()
                except Exception:
                    pass
                raise RobodynoIOError(
                    f"Expected {self.dof} motors, got {len(motors)}"
                )

            self._can_bus = can_bus
            self._motors = list(motors)
            self._sequence = 0
            try:
                self._configure_control_mode()
            except Exception as exc:
                self.close()
                raise RobodynoIOError(f"Failed to configure motor mode: {exc}") from exc
            return self

    def _configure_control_mode(self) -> None:
        mode = self.config.control_mode
        for motor in self._motors:
            if mode == "position":
                motor.position_mode()
            elif mode == "position_filter":
                motor.position_filter_mode(self.config.filter_bandwidth_hz)
            elif mode == "position_track":
                motor.position_track_mode(
                    self.config.track_vel_limit,
                    self.config.track_acc_limit,
                    self.config.track_dec_limit,
                )
            elif mode == "velocity":
                motor.velocity_mode()
            elif mode == "torque":
                motor.torque_mode()

    def _require_open(self) -> None:
        if not self.is_open:
            raise RobodynoIOError("Controller is not open; call open() first")

    def enable(self) -> None:
        """Enable all joint motors.

        In a position control mode, first command every joint to hold its current
        position (read from ``position_source``) so the arm does not jump to a stale
        target when torque comes on. A failed read raises before any motor is enabled.
        """
        with self._lock:
            self._require_open()
            if self.config.read_only:
                raise RobodynoActionError("Cannot enable motors when read_only=True")
            if self.config.control_mode in POSITION_CONTROL_MODES:
                hold = self.read_observation().joint_position
                try:
                    for idx, (motor, val) in enumerate(zip(self._motors, hold)):
                        self._set_position(idx, motor, float(val))
                except Exception as exc:
                    raise RobodynoActionError(f"Failed sending hold position before enable: {exc}") from exc
            for motor in self._motors:
                motor.enable()
            self._enabled = True

    def disable(self) -> None:
        """Disable all joint motors (drops holding torque)."""
        with self._lock:
            self._require_open()
            for motor in self._motors:
                motor.disable()
            self._enabled = False

    def estop(self) -> None:
        """Trigger emergency stop on all joint motors."""
        with self._lock:
            if not self.is_open:
                return
            for motor in self._motors:
                try:
                    motor.estop()
                except Exception as exc:
                    logger.error("Failed to send estop to motor: %s", exc)
            self._enabled = False

    def clear_errors(self) -> None:
        """Clear latched errors on all joint motors."""
        with self._lock:
            self._require_open()
            for motor in self._motors:
                motor.clear_errors()

    def _set_position(self, idx: int, motor: MotorHandle, value: float) -> None:
        """Send joint ``idx``'s position target (joint angle, rad) per ``position_source``.

        Absolute: ``set_abs_pos(value + zero_offset[idx])``; incremental: ``set_pos(value)``.
        """
        if self.config.position_source == "absolute":
            motor.set_abs_pos(value + float(self._zero_offsets[idx]))
        else:
            motor.set_pos(value)

    def read_observation(self) -> RobodynoObservation:
        """Read current position, velocity, and torque from every joint motor.

        Velocity and torque come from ``get_feedback``. Position is
        ``get_abs_pos() - zero_offset`` when ``position_source="absolute"`` (default),
        otherwise the incremental position from ``get_feedback``.
        """
        with self._lock:
            self._require_open()
            positions = np.empty(self.dof, dtype=np.float64)
            velocities = np.empty(self.dof, dtype=np.float64)
            torques = np.empty(self.dof, dtype=np.float64)
            temps: NDArray[np.float64] | None = (
                np.empty(self.dof, dtype=np.float64) if self.config.read_temperature else None
            )

            for idx, motor in enumerate(self._motors):
                feedback = motor.get_feedback(timeout=self.config.read_timeout_s)
                if feedback is None:
                    raise RobodynoIOError(
                        f"Timed out reading feedback from joint {self.config.joint_names[idx]} "
                        f"(id={hex(self.config.joint_ids[idx])})"
                    )
                if len(feedback) != 3 or not np.isfinite(feedback).all():
                    raise RobodynoIOError(
                        f"Invalid feedback from joint {self.config.joint_names[idx]}: {feedback!r}"
                    )
                positions[idx], velocities[idx], torques[idx] = feedback

                if self.config.position_source == "absolute":
                    abs_pos = motor.get_abs_pos(timeout=self.config.read_timeout_s)
                    if abs_pos is None:
                        raise RobodynoIOError(
                            f"Timed out reading absolute position from joint {self.config.joint_names[idx]} "
                            f"(id={hex(self.config.joint_ids[idx])})"
                        )
                    if not math.isfinite(abs_pos):
                        raise RobodynoIOError(
                            f"Invalid absolute position from joint {self.config.joint_names[idx]}: {abs_pos!r}"
                        )
                    positions[idx] = abs_pos - self._zero_offsets[idx]

                if temps is not None:
                    temp = motor.get_temperature(timeout=self.config.read_timeout_s)
                    temps[idx] = float(temp) if temp is not None and math.isfinite(temp) else math.nan

            self._sequence += 1
            return RobodynoObservation(
                timestamp_s=time.monotonic(),
                sequence=self._sequence,
                joint_position=_snapshot(positions),
                joint_velocity=_snapshot(velocities),
                joint_torque=_snapshot(torques),
                motor_temperature=_snapshot(temps) if temps is not None else None,
            )

    def _bound_command(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        mode = self.config.control_mode
        if mode in POSITION_CONTROL_MODES:
            low, high = self._q_min, self._q_max
        elif mode == "velocity":
            lim = self.config.velocity_limit
            low, high = -lim, lim
        else:
            lim = self.config.torque_limit
            low, high = -lim, lim

        if self.config.clip_actions:
            return np.clip(values, low, high)
        if np.any(values < low) or np.any(values > high):
            raise RobodynoActionError(
                f"Command {values.tolist()} exceeds {mode} limits [{low}, {high}]"
            )
        return values

    def send_command(self, command: ArrayLike) -> RobodynoObservation:
        """Validate/clip a joint command, write it to the motors, and return an observation.

        Position commands are joint angles; they go to ``set_abs_pos`` (plus the
        joint's zero offset) or ``set_pos`` per ``position_source``.
        """
        with self._lock:
            self._require_open()
            if self.config.read_only:
                raise RobodynoActionError("Cannot send commands when read_only=True")
            raw = _vector(command, self.dof, "command")
            bounded = self._bound_command(raw)
            mode = self.config.control_mode
            try:
                for idx, (motor, val) in enumerate(zip(self._motors, bounded)):
                    scalar = float(val)
                    if mode in POSITION_CONTROL_MODES:
                        self._set_position(idx, motor, scalar)
                    elif mode == "velocity":
                        motor.set_vel(scalar)
                    else:
                        motor.set_torque(scalar)
            except Exception as exc:
                raise RobodynoActionError(f"Failed sending command to motors: {exc}") from exc

            return self.read_observation()

    def move_to(
        self,
        target: ArrayLike,
        duration_s: float = 2.0,
        steps: int | None = None,
    ) -> RobodynoObservation:
        """Smoothly interpolate from current joint positions to ``target``."""
        _validate_non_negative_finite(duration_s, "duration_s")
        with self._lock:
            self._require_open()
            if self.config.read_only:
                raise RobodynoActionError("Cannot move_to when read_only=True")
            if self.config.control_mode not in POSITION_CONTROL_MODES:
                raise RobodynoActionError(
                    f"move_to requires a position control_mode, got {self.config.control_mode!r}"
                )

            goal = self._bound_command(_vector(target, self.dof, "target"))
            obs = self.read_observation()
            if duration_s == 0:
                return self.send_command(goal)

            n_steps = steps if steps is not None else max(1, int(round(duration_s * self.config.rate_hz)))
            if n_steps < 1:
                raise ValueError("steps must be >= 1")
            start = obs.joint_position
            dt = duration_s / n_steps
            for step_idx in range(1, n_steps + 1):
                alpha = 0.5 * (1.0 - math.cos(math.pi * step_idx / n_steps))
                waypoint = start + alpha * (goal - start)
                obs = self.send_command(waypoint)
                if dt > 0:
                    time.sleep(dt)
            return obs

    def save_unload(
        self,
        duration_s: float = 2.0,
        torque_threshold: float = 0.1,
        steps: int | None = None,
        settle_timeout_s: float = 1.0,
    ) -> RobodynoObservation:
        """Steadily reduce holding torque toward zero, then disable when torque is low enough."""
        _validate_non_negative_finite(duration_s, "duration_s")
        _validate_non_negative_finite(torque_threshold, "torque_threshold")
        _validate_non_negative_finite(settle_timeout_s, "settle_timeout_s")
        if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps < 1):
            raise ValueError("steps must be an integer >= 1")

        with self._lock:
            self._require_open()
            if self.config.read_only:
                raise RobodynoActionError("Cannot save_unload when read_only=True")

            obs = self.read_observation()
            if np.all(np.abs(obs.joint_torque) <= torque_threshold):
                self.disable()
                return obs

            try:
                for motor in self._motors:
                    motor.torque_mode()

                start_torque = np.clip(
                    obs.joint_torque,
                    -self.config.torque_limit,
                    self.config.torque_limit,
                )

                if duration_s == 0:
                    for motor in self._motors:
                        motor.set_torque(0.0)
                    obs = self.read_observation()
                else:
                    n_steps = (
                        steps
                        if steps is not None
                        else max(1, int(round(duration_s * self.config.rate_hz)))
                    )
                    dt = duration_s / n_steps
                    for step_idx in range(1, n_steps + 1):
                        alpha = 0.5 * (1.0 - math.cos(math.pi * step_idx / n_steps))
                        target_torque = start_torque * (1.0 - alpha)
                        for motor, val in zip(self._motors, target_torque):
                            motor.set_torque(float(val))
                        obs = self.read_observation()
                        if np.all(np.abs(obs.joint_torque) <= torque_threshold):
                            break
                        if dt > 0:
                            time.sleep(dt)

                if np.any(np.abs(obs.joint_torque) > torque_threshold) and settle_timeout_s > 0:
                    for motor in self._motors:
                        motor.set_torque(0.0)
                    poll_dt = 1.0 / self.config.rate_hz
                    deadline = time.monotonic() + settle_timeout_s
                    while time.monotonic() < deadline:
                        time.sleep(min(poll_dt, max(0.0, deadline - time.monotonic())))
                        obs = self.read_observation()
                        if np.all(np.abs(obs.joint_torque) <= torque_threshold):
                            break

                if np.any(np.abs(obs.joint_torque) > torque_threshold):
                    logger.warning(
                        "Torque still above threshold %.4f Nm after unload: %s",
                        torque_threshold,
                        obs.joint_torque.tolist(),
                    )
            except RobodynoIOError:
                raise
            except Exception as exc:
                raise RobodynoActionError(f"Failed during save_unload: {exc}") from exc

            self.disable()
            self._configure_control_mode()
            return obs

    def close(self) -> None:
        """Optionally disable motors and disconnect the CAN bus."""
        with self._lock:
            if self.config.disable_on_close and self._motors:
                for motor in self._motors:
                    try:
                        motor.disable()
                    except Exception as exc:
                        logger.warning("Failed to disable motor during close: %s", exc)
            self._enabled = False
            if self._can_bus is not None:
                try:
                    self._can_bus.disconnect()
                except Exception as exc:
                    logger.warning("Failed to disconnect CAN bus: %s", exc)
            self._can_bus = None
            self._motors = []


class RobodynoArmEnv:
    """Gymnasium-style RL environment wrapping ``RobodynoArmController``.

    Observation vector: ``[joint_position, joint_velocity, joint_torque]`` with
    shape ``(3 * dof,)`` and dtype ``float64``.
    """

    def __init__(
        self,
        config: RobodynoArmConfig | None = None,
        *,
        controller: RobodynoArmController | None = None,
        reward_fn: Callable[[RobodynoObservation, NDArray[np.float64]], float] | None = None,
        terminated_fn: Callable[[RobodynoObservation], bool] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.controller = controller or RobodynoArmController(config)
        self.config = self.controller.config
        self._reward_fn = reward_fn
        self._terminated_fn = terminated_fn
        self._sleep = sleep_fn

        self._step_count = 0
        self._last_step_time: float | None = None
        self._last_obs: RobodynoObservation | None = None
        self._last_position_target: NDArray[np.float64] | None = None

    @property
    def dof(self) -> int:
        return self.controller.dof

    @property
    def action_dim(self) -> int:
        return self.controller.dof

    @property
    def obs_dim(self) -> int:
        return 3 * self.controller.dof

    @property
    def joint_limits(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self.controller.joint_limits

    def __enter__(self) -> RobodynoArmEnv:
        self.controller.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def observe(self) -> NDArray[np.float64]:
        """Read a fresh observation vector from hardware."""
        obs = self.controller.read_observation()
        self._last_obs = obs
        return obs.as_vector()

    def reset(
        self,
        *,
        target: ArrayLike | None = None,
        move_to_target: bool = True,
        duration_s: float = 2.0,
    ) -> tuple[NDArray[np.float64], dict]:
        """Open/enable hardware if needed, optionally home the arm, and return (obs, info)."""
        if not self.controller.is_open:
            self.controller.open()
        if not self.controller.config.read_only and not self.controller.is_enabled:
            self.controller.enable()

        if move_to_target and not self.controller.config.read_only:
            goal = self.config.initial_position if target is None else target
            obs = self.controller.move_to(goal, duration_s=duration_s)
        else:
            obs = self.controller.read_observation()

        self._step_count = 0
        self._last_obs = obs
        self._last_position_target = obs.joint_position.copy()
        self._last_step_time = time.monotonic()
        return obs.as_vector(), {"observation": obs, "step_count": 0}

    def step(
        self,
        action: ArrayLike,
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict]:
        """Apply one RL action, pace to ``rate_hz``, and return (obs, reward, terminated, truncated, info)."""
        act = _vector(action, self.action_dim, "action")

        if self.config.action_mode == "delta_position":
            if self._last_position_target is None:
                base = self.controller.read_observation().joint_position
            else:
                base = self._last_position_target
            command = base + self.config.action_scale * act
        else:
            command = act

        obs = self.controller.send_command(command)

        dt = 1.0 / self.config.rate_hz
        now = time.monotonic()
        if self._last_step_time is not None:
            remaining = dt - (now - self._last_step_time)
            if remaining > 0:
                self._sleep(remaining)
        self._last_step_time = time.monotonic()

        self._step_count += 1
        self._last_obs = obs
        if self.config.action_mode in ("position", "delta_position"):
            q_min, q_max = self.controller.joint_limits
            self._last_position_target = np.clip(command, q_min, q_max)

        reward = float(self._reward_fn(obs, act)) if self._reward_fn is not None else 0.0
        terminated = bool(self._terminated_fn(obs)) if self._terminated_fn is not None else False
        truncated = self._step_count >= self.config.max_episode_steps
        info = {
            "observation": obs,
            "step_count": self._step_count,
            "command": command,
        }
        return obs.as_vector(), reward, terminated, truncated, info

    def close(self) -> None:
        self.controller.close()
