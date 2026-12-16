"""Unit tests for pure-Python Robodyno arm hardware controller and RL env."""

from __future__ import annotations

import numpy as np
import pytest

from mmic_project.hardware import (
    RobodynoActionError,
    RobodynoArmConfig,
    RobodynoArmController,
    RobodynoArmEnv,
    RobodynoIOError,
)


class FakeMotor:
    """Fake Robodyno motor.

    ``pos`` is the incremental position; the absolute position is
    ``pos + abs_offset`` (on real motors the two frames differ by an arbitrary
    offset that changes on every power-up).
    """

    def __init__(self, motor_id: int, initial_pos: float = 0.0, abs_offset: float = 0.0) -> None:
        self.id = motor_id
        self.pos = initial_pos
        self.abs_offset = abs_offset
        self.vel = 0.0
        self.torque = 0.0
        self.temperature = 35.0
        self.enabled = False
        self.mode: tuple | None = None
        self.timeout_next = False
        self.abs_timeout_next = False
        self.commands: list[tuple[str, float | None]] = []

    def enable(self) -> None:
        self.commands.append(("enable", None))
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def estop(self) -> None:
        self.enabled = False

    def clear_errors(self) -> None:
        pass

    def position_mode(self) -> None:
        self.mode = ("position",)

    def position_filter_mode(self, bandwidth: float) -> None:
        self.mode = ("position_filter", bandwidth)

    def position_track_mode(self, vel: float, acc: float, dec: float) -> None:
        self.mode = ("position_track", vel, acc, dec)

    def velocity_mode(self) -> None:
        self.mode = ("velocity",)

    def torque_mode(self) -> None:
        self.mode = ("torque",)

    def set_pos(self, pos: float, vel_ff: float = 0.0, torque_ff: float = 0.0) -> None:
        self.commands.append(("pos", pos))
        self.pos = pos

    def set_abs_pos(self, pos: float, vel_ff: float = 0.0, torque_ff: float = 0.0) -> None:
        self.commands.append(("abs_pos", pos))
        self.pos = pos - self.abs_offset

    def set_vel(self, vel: float, torque_ff: float = 0.0) -> None:
        self.commands.append(("vel", vel))
        self.vel = vel

    def set_torque(self, torque: float) -> None:
        self.commands.append(("torque", torque))
        self.torque = torque

    def get_feedback(self, timeout: float | None = None):
        if self.timeout_next:
            return None
        return (self.pos, self.vel, self.torque)

    def get_abs_pos(self, timeout: float | None = None):
        if self.abs_timeout_next:
            return None
        return self.pos + self.abs_offset

    def get_temperature(self, timeout: float | None = None):
        return self.temperature


class FakeCanBus:
    def __init__(self) -> None:
        self.disconnected = False

    def disconnect(self) -> None:
        self.disconnected = True


def make_factory(initial_positions=None, abs_offsets=None):
    created: dict[str, object] = {}

    def factory(joint_ids, can_channel):
        bus = FakeCanBus()
        positions = initial_positions or [0.0] * len(joint_ids)
        offsets = abs_offsets or [0.0] * len(joint_ids)
        motors = [FakeMotor(mid, pos, off) for mid, pos, off in zip(joint_ids, positions, offsets)]
        created["bus"] = bus
        created["motors"] = motors
        return bus, motors

    return factory, created


def test_config_validation():
    with pytest.raises(ValueError):
        RobodynoArmConfig(joint_ids=())
    with pytest.raises(ValueError):
        RobodynoArmConfig(joint_names=("j1",), joint_ids=(0x10, 0x11))
    with pytest.raises(ValueError):
        RobodynoArmConfig(action_mode="velocity", control_mode="position_filter")
    with pytest.raises(ValueError):
        RobodynoArmConfig(initial_position=(10.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        RobodynoArmConfig(position_source="encoder")
    assert RobodynoArmConfig().position_source == "absolute"


def test_controller_lifecycle_and_observation():
    factory, created = make_factory([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    cfg = RobodynoArmConfig(read_temperature=True, disable_on_close=True)
    with RobodynoArmController(cfg, transport_factory=factory) as ctrl:
        assert ctrl.is_open
        ctrl.enable()
        assert ctrl.is_enabled
        obs = ctrl.read_observation()
        assert obs.sequence == 2  # enable() reads once to hold the current position

        assert np.allclose(obs.joint_position, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        assert obs.motor_temperature is not None
        assert np.allclose(obs.motor_temperature, 35.0)
        with pytest.raises(ValueError):
            obs.joint_position[0] = 9.9
    assert not ctrl.is_open
    assert created["bus"].disconnected
    assert all(not m.enabled for m in created["motors"])


def test_controller_clipping_and_read_only():
    factory, _ = make_factory()
    ctrl = RobodynoArmController(
        RobodynoArmConfig(clip_actions=True), transport_factory=factory
    ).open()
    ctrl.enable()
    obs = ctrl.send_command([10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.isclose(obs.joint_position[0], ctrl.joint_limits[1][0])
    ctrl.close()

    ro_ctrl = RobodynoArmController(
        RobodynoArmConfig(read_only=True), transport_factory=factory
    ).open()
    with pytest.raises(RobodynoActionError):
        ro_ctrl.enable()
    with pytest.raises(RobodynoActionError):
        ro_ctrl.send_command([0.0] * 6)
    ro_ctrl.close()


def test_controller_timeout_raises_io_error():
    factory, created = make_factory()
    ctrl = RobodynoArmController(transport_factory=factory).open()
    created["motors"][2].timeout_next = True
    with pytest.raises(RobodynoIOError):
        ctrl.read_observation()
    ctrl.close()


def test_rl_env_reset_and_step_delta_position():
    factory, _ = make_factory([0.0] * 6)
    cfg = RobodynoArmConfig(
        action_mode="delta_position",
        action_scale=0.1,
        rate_hz=100.0,
        max_episode_steps=3,
    )
    sleeps: list[float] = []
    env = RobodynoArmEnv(
        cfg,
        controller=RobodynoArmController(cfg, transport_factory=factory),
        reward_fn=lambda obs, act: float(-np.sum(obs.joint_position**2)),
        sleep_fn=sleeps.append,
    )
    obs, info = env.reset(duration_s=0.0)
    assert obs.shape == (18,)
    assert info["step_count"] == 0
    assert np.allclose(obs[:6], cfg.initial_position)

    obs1, reward, terminated, truncated, info1 = env.step([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.isclose(obs1[0], cfg.initial_position[0] + 0.1)
    assert not terminated
    assert not truncated
    assert reward < 0.0
    assert info1["step_count"] == 1

    env.step([0.0] * 6)
    _, _, _, truncated3, _ = env.step([0.0] * 6)
    assert truncated3
    env.close()


def test_save_unload_ramps_torque_and_disables():
    factory, created = make_factory([0.0] * 6)
    ctrl = RobodynoArmController(
        RobodynoArmConfig(control_mode="position_filter", filter_bandwidth_hz=20.0),
        transport_factory=factory,
    ).open()
    ctrl.enable()

    initial_torques = [1.2, -0.8, 0.5, 0.05, 0.3, -0.2]
    for motor, tau in zip(created["motors"], initial_torques):
        motor.torque = tau

    obs = ctrl.save_unload(duration_s=0.02, torque_threshold=0.1, steps=5, settle_timeout_s=0.02)

    assert not ctrl.is_enabled
    assert all(not m.enabled for m in created["motors"])
    assert all(m.mode == ("position_filter", 20.0) for m in created["motors"])
    assert np.all(np.abs(obs.joint_torque) <= 0.1)

    m0_torques = [val for kind, val in created["motors"][0].commands if kind == "torque"]
    assert len(m0_torques) == 5
    assert m0_torques[0] < 1.2
    assert m0_torques[-1] == pytest.approx(0.0)
    assert all(a >= b for a, b in zip(m0_torques, m0_torques[1:]))
    ctrl.close()


def test_save_unload_already_low_torque_and_read_only():
    factory, created = make_factory([0.0] * 6)
    ctrl = RobodynoArmController(transport_factory=factory).open()
    ctrl.enable()
    for motor in created["motors"]:
        motor.torque = 0.02

    obs = ctrl.save_unload(torque_threshold=0.1)
    assert not ctrl.is_enabled
    assert all(not m.enabled for m in created["motors"])
    assert all(
        not [c for c in m.commands if c[0] == "torque"] for m in created["motors"]
    )
    assert np.allclose(obs.joint_torque, 0.02)
    ctrl.close()

    ro_ctrl = RobodynoArmController(
        RobodynoArmConfig(read_only=True), transport_factory=factory
    ).open()
    with pytest.raises(RobodynoActionError):
        ro_ctrl.save_unload()
    ro_ctrl.close()


# Absolute vs incremental frames differ by an offset that changes on every
# power-up (measured on the real arm: 0.4-122 deg); see README "Robodyno zero".
ABS_OFFSETS = [0.1, -1.0, 2.1, 0.03, -1.6, 0.7]


def test_absolute_position_source_reads_and_commands_absolute_frame():
    factory, created = make_factory([0.0] * 6, ABS_OFFSETS)
    ctrl = RobodynoArmController(transport_factory=factory).open()
    obs = ctrl.read_observation()
    assert np.allclose(obs.joint_position, ABS_OFFSETS)

    ctrl.enable()
    target = [0.2, -0.1, 0.3, 0.0, 0.5, -0.4]
    obs = ctrl.send_command(target)
    assert np.allclose(obs.joint_position, target)
    for motor, val in zip(created["motors"], target):
        assert motor.commands[-1] == ("abs_pos", pytest.approx(val))
        assert not [c for c in motor.commands if c[0] == "pos"]
    ctrl.close()


def test_incremental_position_source_keeps_legacy_behaviour():
    factory, created = make_factory([0.0] * 6, ABS_OFFSETS)
    ctrl = RobodynoArmController(
        RobodynoArmConfig(position_source="incremental"), transport_factory=factory
    ).open()
    assert np.allclose(ctrl.read_observation().joint_position, 0.0)
    ctrl.enable()
    obs = ctrl.send_command([0.1] * 6)
    assert np.allclose(obs.joint_position, 0.1)
    for motor in created["motors"]:
        assert motor.commands[-1] == ("pos", pytest.approx(0.1))
        assert not [c for c in motor.commands if c[0] == "abs_pos"]
    ctrl.close()


@pytest.mark.parametrize("source,kind", [("absolute", "abs_pos"), ("incremental", "pos")])
def test_enable_holds_current_position_before_enabling(source, kind):
    start = [0.3, -0.2, 0.1, 0.0, 0.4, -0.5]
    factory, created = make_factory(start, ABS_OFFSETS)
    ctrl = RobodynoArmController(
        RobodynoArmConfig(position_source=source), transport_factory=factory
    ).open()
    ctrl.enable()
    for motor, p, off in zip(created["motors"], start, ABS_OFFSETS):
        expected = p + off if source == "absolute" else p
        assert motor.commands == [(kind, pytest.approx(expected)), ("enable", None)]
    ctrl.close()


def test_enable_in_torque_mode_sends_no_position():
    factory, created = make_factory()
    ctrl = RobodynoArmController(
        RobodynoArmConfig(control_mode="torque", action_mode="torque"), transport_factory=factory
    ).open()
    ctrl.enable()
    assert all(m.commands == [("enable", None)] for m in created["motors"])
    ctrl.close()


def test_absolute_read_timeout_raises_and_enable_does_not_enable():
    factory, created = make_factory()
    ctrl = RobodynoArmController(transport_factory=factory).open()
    created["motors"][4].abs_timeout_next = True
    with pytest.raises(RobodynoIOError):
        ctrl.read_observation()
    with pytest.raises(RobodynoIOError):
        ctrl.enable()
    assert not ctrl.is_enabled
    assert all(not m.enabled for m in created["motors"])
    ctrl.close()
