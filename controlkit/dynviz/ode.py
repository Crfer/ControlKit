"""Numerical ODE integrators for 2D teaching examples."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp


FloatArray = NDArray[np.float64]
ODEFunction = Callable[[float, FloatArray, Any], FloatArray]


def _validate_time_span(t0: float, tf: float, dt: float) -> None:
    if dt <= 0.0:
        raise ValueError("dt must be strictly positive.")
    if tf <= t0:
        raise ValueError("tf must be greater than t0.")


def _validate_state_2d(x0: NDArray[np.float64] | list[float] | tuple[float, float]) -> FloatArray:
    x0_arr = np.asarray(x0, dtype=float).reshape(-1)
    if x0_arr.size != 2:
        raise ValueError("This v0.1 module supports only 2D systems: x0 must have length 2.")
    if not np.all(np.isfinite(x0_arr)):
        raise ValueError("x0 must contain finite values only.")
    return x0_arr


def _build_time_grid(t0: float, tf: float, dt: float) -> FloatArray:
    steps = int(np.floor((tf - t0) / dt))
    t = t0 + dt * np.arange(steps + 1, dtype=float)
    if t[-1] < tf:
        t = np.append(t, tf)
    return t


def rk4(
    f: ODEFunction,
    t0: float,
    x0: NDArray[np.float64] | list[float] | tuple[float, float],
    tf: float,
    dt: float,
    params: Any = None,
) -> tuple[FloatArray, FloatArray]:
    """Integrate a 2D ODE using fixed-step classical RK4.

    Parameters
    ----------
    f:
        Derivative callback with signature ``f(t, x, params)``.
    t0, tf:
        Initial and final time.
    x0:
        Initial state vector with shape ``(2,)``.
    dt:
        Time step used to advance the solver.
    params:
        Optional parameter bundle forwarded to ``f``.
    """
    _validate_time_span(t0, tf, dt)
    x0_arr = _validate_state_2d(x0)

    t = _build_time_grid(t0, tf, dt)
    x = np.zeros((t.size, 2), dtype=float)
    x[0] = x0_arr

    for k in range(t.size - 1):
        h = t[k + 1] - t[k]
        tk = t[k]
        xk = x[k]

        k1 = np.asarray(f(tk, xk, params), dtype=float).reshape(-1)
        k2 = np.asarray(f(tk + 0.5 * h, xk + 0.5 * h * k1, params), dtype=float).reshape(-1)
        k3 = np.asarray(f(tk + 0.5 * h, xk + 0.5 * h * k2, params), dtype=float).reshape(-1)
        k4 = np.asarray(f(tk + h, xk + h * k3, params), dtype=float).reshape(-1)

        if k1.size != 2 or k2.size != 2 or k3.size != 2 or k4.size != 2:
            raise ValueError("f must return a 2D derivative vector.")

        x[k + 1] = xk + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return t, x


def solve_ivp_wrapper(
    f: ODEFunction,
    t0: float,
    x0: NDArray[np.float64] | list[float] | tuple[float, float],
    tf: float,
    dt: float,
    params: Any = None,
    method: str = "RK45",
) -> tuple[FloatArray, FloatArray]:
    """Integrate a 2D ODE using :func:`scipy.integrate.solve_ivp` on a fixed output grid."""
    _validate_time_span(t0, tf, dt)
    x0_arr = _validate_state_2d(x0)
    t_eval = _build_time_grid(t0, tf, dt)

    def wrapped(t: float, x: FloatArray) -> FloatArray:
        dx = np.asarray(f(t, x, params), dtype=float).reshape(-1)
        if dx.size != 2:
            raise ValueError("f must return a 2D derivative vector.")
        return dx

    sol = solve_ivp(
        fun=wrapped,
        t_span=(t0, tf),
        y0=x0_arr,
        t_eval=t_eval,
        method=method,
        vectorized=False,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")

    return np.asarray(sol.t, dtype=float), np.asarray(sol.y.T, dtype=float)
