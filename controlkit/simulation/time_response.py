"""Time-domain response utilities for state-space systems."""

from __future__ import annotations

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import StateSpace as ScipyStateSpace
from scipy.signal import impulse, step

from controlkit.systems.lti import StateSpace


FloatArray = NDArray[np.float64]


def _validate_time_vector(t: ArrayLike) -> FloatArray:
    arr = np.asarray(t, dtype=float)
    if arr.ndim != 1:
        raise ValueError("time vector must be 1D.")
    if arr.size < 2:
        raise ValueError("time vector must contain at least two points.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("time vector must contain finite values only.")
    if np.any(np.diff(arr) <= 0):
        raise ValueError("time vector must be strictly increasing.")
    return arr


def _to_scipy_ss(system: StateSpace) -> ScipyStateSpace:
    return ScipyStateSpace(system.A, system.B, system.C, system.D)


def step_response(system: StateSpace, t: ArrayLike) -> Tuple[FloatArray, FloatArray]:
    """Compute the step response for a SISO state-space model."""
    if system.ninputs != 1 or system.noutputs != 1:
        raise ValueError("step_response currently supports SISO systems only.")

    t_arr = _validate_time_vector(t)
    tout, y = step(_to_scipy_ss(system), T=t_arr)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    return np.asarray(tout, dtype=float), y_arr


def impulse_response(system: StateSpace, t: ArrayLike) -> Tuple[FloatArray, FloatArray]:
    """Compute the impulse response for a SISO state-space model."""
    if system.ninputs != 1 or system.noutputs != 1:
        raise ValueError("impulse_response currently supports SISO systems only.")

    t_arr = _validate_time_vector(t)
    tout, y = impulse(_to_scipy_ss(system), T=t_arr)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    return np.asarray(tout, dtype=float), y_arr


def step_plot(system: StateSpace, t: ArrayLike):
    """Generate a simple step response plot and return figure and axis."""
    t_out, y = step_response(system, t)
    fig, ax = plt.subplots(1, 1)
    ax.plot(t_out, y)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Output")
    ax.set_title("Step Response")
    ax.grid(True, which="both", ls=":")
    return fig, ax
