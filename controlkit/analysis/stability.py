"""Stability and pole/zero utilities for teaching-oriented LTI analysis."""

from __future__ import annotations

from typing import Tuple


def poles(sys):
    """Return system poles.

    - StateSpace: eigenvalues of A
    - TransferFunction: roots of denominator
    """
    import numpy as np

    from controlkit.systems.lti import StateSpace, TransferFunction

    if isinstance(sys, StateSpace):
        return np.linalg.eigvals(sys.A)
    if isinstance(sys, TransferFunction):
        return np.roots(sys.denominator)
    raise TypeError("sys must be a StateSpace or TransferFunction instance.")


def zeros(sys):
    """Return system zeros.

    - TransferFunction: roots of numerator
    - StateSpace: SISO only, via scipy.signal.ss2zpk
    """
    import numpy as np

    from scipy.signal import ss2zpk

    from controlkit.systems.lti import StateSpace, TransferFunction

    if isinstance(sys, TransferFunction):
        return np.roots(sys.numerator)

    if isinstance(sys, StateSpace):
        if sys.ninputs != 1 or sys.noutputs != 1:
            raise ValueError("zeros(StateSpace) supports SISO systems only.")
        z, _, _ = ss2zpk(sys.A, sys.B, sys.C, sys.D)
        return np.asarray(z, dtype=complex)

    raise TypeError("sys must be a StateSpace or TransferFunction instance.")


def is_stable(sys) -> bool:
    """Return True if poles indicate asymptotic stability.

    Continuous-time criterion: Re(p) < 0
    Discrete-time criterion: |p| < 1
    """
    import numpy as np

    ps = poles(sys)
    dt = getattr(sys, "dt", None)
    if dt is None:
        return bool(np.all(np.real(ps) < 0.0))
    return bool(np.all(np.abs(ps) < 1.0))


def damping(sys) -> Tuple["np.ndarray", "np.ndarray"]:
    """Return natural frequency and damping ratio from complex poles.

    For didactic use, only supports continuous-time SISO StateSpace systems and
    returns values for poles with positive imaginary part.
    """
    import numpy as np

    from controlkit.systems.lti import StateSpace

    if not isinstance(sys, StateSpace):
        raise TypeError("damping only supports StateSpace systems.")
    if sys.dt is not None:
        raise ValueError("damping currently supports continuous-time systems only.")
    if sys.ninputs != 1 or sys.noutputs != 1:
        raise ValueError("damping currently supports SISO systems only.")

    ps = np.asarray(poles(sys), dtype=complex)
    selected = ps[np.imag(ps) > 1e-12]
    if selected.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    wn = np.abs(selected)
    zeta = -np.real(selected) / np.maximum(wn, np.finfo(float).tiny)
    return wn.astype(float), zeta.astype(float)
