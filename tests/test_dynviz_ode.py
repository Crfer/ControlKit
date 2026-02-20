"""Tests for dynviz ODE integrators."""

import numpy as np

from controlkit.dynviz.ode import rk4, solve_ivp_wrapper


def harmonic_oscillator(t: float, x: np.ndarray, params: None) -> np.ndarray:
    """x1' = x2, x2' = -x1."""
    _ = t, params
    return np.array([x[1], -x[0]], dtype=float)


def test_rk4_harmonic_oscillator_low_rms_error() -> None:
    """RK4 should approximate sin/cos solution with small RMS error for small dt."""
    t, x = rk4(harmonic_oscillator, t0=0.0, x0=[1.0, 0.0], tf=2.0 * np.pi, dt=0.005)

    x1_true = np.cos(t)
    x2_true = -np.sin(t)
    rms = np.sqrt(np.mean((x[:, 0] - x1_true) ** 2 + (x[:, 1] - x2_true) ** 2))

    assert rms < 1e-5


def test_shapes_and_determinism_rk4_and_solve_ivp_wrapper() -> None:
    """Integrators should return deterministic outputs and consistent shapes."""
    t1, x1 = rk4(harmonic_oscillator, t0=0.0, x0=[1.0, 0.0], tf=1.0, dt=0.01)
    t2, x2 = rk4(harmonic_oscillator, t0=0.0, x0=[1.0, 0.0], tf=1.0, dt=0.01)

    assert t1.shape == t2.shape
    assert x1.shape == x2.shape
    np.testing.assert_allclose(t1, t2)
    np.testing.assert_allclose(x1, x2)

    ts, xs = solve_ivp_wrapper(harmonic_oscillator, t0=0.0, x0=[1.0, 0.0], tf=1.0, dt=0.01)
    assert ts.ndim == 1
    assert xs.ndim == 2
    assert xs.shape[0] == ts.size
    assert xs.shape[1] == 2
