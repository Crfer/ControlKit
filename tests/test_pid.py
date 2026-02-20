"""Tests for educational PID controller block."""

from controlkit.controllers.pid import PID


def test_pid_determinism() -> None:
    pid1 = PID(1.5, 0.3, 0.1, dt=0.01, umin=-1.0, umax=1.0)
    pid2 = PID(1.5, 0.3, 0.1, dt=0.01, umin=-1.0, umax=1.0)

    errors = [0.2, 0.1, -0.05, 0.0, 0.3, -0.2]
    out1 = [pid1.update(e) for e in errors]
    out2 = [pid2.update(e) for e in errors]
    assert out1 == out2


def test_pid_saturation_respects_limits() -> None:
    pid = PID(10.0, 2.0, 0.5, dt=0.01, umin=-0.5, umax=0.5)
    u_pos = pid.update(10.0)
    u_neg = pid.update(-10.0)
    assert -0.5 <= u_pos <= 0.5
    assert -0.5 <= u_neg <= 0.5


def test_pid_clamp_anti_windup_prevents_unbounded_integrator_growth() -> None:
    pid = PID(0.0, 5.0, 0.0, dt=0.1, umin=-1.0, umax=1.0, anti_windup="clamp")

    for _ in range(200):
        u = pid.update(10.0)
        assert u == 1.0

    assert abs(pid._integral) < 1e-12
