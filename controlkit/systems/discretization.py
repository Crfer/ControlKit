"""Continuous/discrete conversion helpers for state-space models."""

from __future__ import annotations

import numpy as np
from scipy.signal import cont2discrete

from controlkit.systems.lti import StateSpace


def c2d(system: StateSpace, dt: float, method: str = "zoh") -> StateSpace:
    """Discretize a continuous-time state-space model.

    Supported methods in v0.2: ``zoh`` and ``tustin``.
    """
    if dt is None or dt <= 0.0:
        raise ValueError("dt must be provided and strictly positive.")
    if system.dt is not None:
        raise ValueError("c2d expects a continuous-time system (sys.dt must be None).")

    method_norm = method.lower()
    if method_norm not in {"zoh", "tustin"}:
        raise ValueError("method must be either 'zoh' or 'tustin'.")

    scipy_method = "bilinear" if method_norm == "tustin" else "zoh"
    a_d, b_d, c_d, d_d, _ = cont2discrete(
        (system.A, system.B, system.C, system.D), dt=dt, method=scipy_method
    )
    return StateSpace(np.asarray(a_d), np.asarray(b_d), np.asarray(c_d), np.asarray(d_d), dt=dt)


def d2c(system: StateSpace, method: str = "tustin") -> StateSpace:
    """Approximate discrete-to-continuous conversion for state-space models.

    Only Tustin inverse is supported in v0.2.
    """
    if system.dt is None:
        raise ValueError("d2c expects a discrete-time system with sys.dt defined.")
    if method.lower() != "tustin":
        raise ValueError("d2c currently supports only method='tustin'.")

    dt = system.dt
    ad, bd, cd, dd = system.A, system.B, system.C, system.D
    n = ad.shape[0]
    i = np.eye(n)

    inv_ad_plus_i = np.linalg.inv(ad + i)
    a = (2.0 / dt) * (ad - i) @ inv_ad_plus_i

    i_minus = i - 0.5 * dt * a
    b = (i_minus @ bd) / dt
    c = cd @ i_minus
    d = dd - 0.5 * (c @ bd)

    return StateSpace(np.asarray(a), np.asarray(b), np.asarray(c), np.asarray(d), dt=None)
