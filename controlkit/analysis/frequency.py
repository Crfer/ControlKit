"""Frequency-domain analysis utilities for state-space systems."""

from __future__ import annotations

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import StateSpace as ScipyStateSpace

from controlkit.systems.lti import StateSpace


FloatArray = NDArray[np.float64]


def _validate_frequency_vector(w: ArrayLike) -> FloatArray:
    arr = np.asarray(w, dtype=float)
    if arr.ndim != 1:
        raise ValueError("frequency vector must be 1D.")
    if arr.size < 1:
        raise ValueError("frequency vector must not be empty.")
    if np.any(arr <= 0.0):
        raise ValueError("all frequencies must be strictly positive.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("frequency vector must contain finite values only.")
    return arr


def frequency_response(system: StateSpace, w: ArrayLike) -> Tuple[FloatArray, FloatArray, FloatArray]:
    """Return magnitude and phase response for a SISO state-space model.

    Phase is returned in radians.
    """
    if system.ninputs != 1 or system.noutputs != 1:
        raise ValueError("frequency_response currently supports SISO systems only.")

    w_arr = _validate_frequency_vector(w)
    scipy_ss = ScipyStateSpace(system.A, system.B, system.C, system.D)
    _, h = scipy_ss.freqresp(w=w_arr)

    mag = np.abs(h).reshape(-1)
    phase = np.unwrap(np.angle(h)).reshape(-1)
    return w_arr, mag, phase


def bode_plot(system: StateSpace, w: ArrayLike):
    """Plot Bode magnitude (dB) and phase (deg) for a SISO system."""
    w_arr, mag, phase = frequency_response(system, w)

    mag_db = 20.0 * np.log10(np.maximum(mag, np.finfo(float).tiny))
    phase_deg = np.rad2deg(phase)

    fig, (ax_mag, ax_phase) = plt.subplots(2, 1, sharex=True)
    ax_mag.semilogx(w_arr, mag_db)
    ax_mag.set_ylabel("Magnitude [dB]")
    ax_mag.grid(True, which="both", ls=":")

    ax_phase.semilogx(w_arr, phase_deg)
    ax_phase.set_ylabel("Phase [deg]")
    ax_phase.set_xlabel("Frequency [rad/s]")
    ax_phase.grid(True, which="both", ls=":")

    fig.suptitle("Bode Plot")
    return fig, (ax_mag, ax_phase)


def nyquist_plot(system: StateSpace, w: ArrayLike):
    """Plot Nyquist curve for a SISO system."""
    _, mag, phase = frequency_response(system, w)
    h = mag * np.exp(1j * phase)

    fig, ax = plt.subplots(1, 1)
    ax.plot(h.real, h.imag, label="G(jw)")
    ax.plot(h.real, -h.imag, ls="--", label="Conjugate")
    ax.set_xlabel("Re")
    ax.set_ylabel("Im")
    ax.set_title("Nyquist Plot")
    ax.grid(True, which="both", ls=":")
    ax.legend()
    return fig, ax
