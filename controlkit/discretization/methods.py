"""Continuous-to-discrete conversions (minimum v0.1 API)."""

from __future__ import annotations

import numpy as np
from scipy.signal import cont2discrete

from controlkit.systems.lti import StateSpace


def c2d(system: StateSpace, dt: float, method: str = "zoh") -> StateSpace:
    """Discretize a continuous state-space system.

    Parameters
    ----------
    system:
        Continuous-time state-space model.
    dt:
        Sampling time in seconds. Must be strictly positive.
    method:
        Discretization method. Supported in v0.1: "zoh" and "tustin".
    """
    if dt <= 0.0:
        raise ValueError("dt must be strictly positive.")

    method_norm = method.lower()
    if method_norm not in {"zoh", "tustin"}:
        raise ValueError("method must be either 'zoh' or 'tustin'.")

    scipy_method = "bilinear" if method_norm == "tustin" else "zoh"

    a_d, b_d, c_d, d_d, _ = cont2discrete(
        (system.A, system.B, system.C, system.D),
        dt=dt,
        method=scipy_method,
    )
    return StateSpace(np.asarray(a_d), np.asarray(b_d), np.asarray(c_d), np.asarray(d_d))
