"""LTI system representations used across controlkit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import tf2ss

FloatArray = NDArray[np.float64]


def _as_1d_float_array(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array-like sequence.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values only.")
    return arr


def _as_2d_float_array(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array-like matrix.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values only.")
    return arr


@dataclass(frozen=True)
class TransferFunction:
    """Transfer function model.

    Coefficients are stored in descending powers. If ``dt`` is ``None`` the model
    is interpreted as continuous-time; otherwise discrete-time with sampling time
    ``dt``.
    """

    numerator: FloatArray
    denominator: FloatArray
    dt: float | None

    def __init__(self, numerator: ArrayLike, denominator: ArrayLike, dt: float | None = None) -> None:
        num = _as_1d_float_array(numerator, "numerator")
        den = _as_1d_float_array(denominator, "denominator")

        if np.isclose(den[0], 0.0):
            raise ValueError("denominator leading coefficient must be non-zero.")
        if dt is not None and dt <= 0.0:
            raise ValueError("dt must be strictly positive when provided.")

        object.__setattr__(self, "numerator", num)
        object.__setattr__(self, "denominator", den)
        object.__setattr__(self, "dt", dt)

    def to_state_space(self) -> StateSpace:
        """Convert transfer function to state-space form."""
        a, b, c, d = tf2ss(self.numerator, self.denominator)
        return StateSpace(a, b, c, d, dt=self.dt)


@dataclass(frozen=True)
class StateSpace:
    """State-space model.

    Continuous if ``dt`` is ``None`` and discrete otherwise.
    """

    A: FloatArray
    B: FloatArray
    C: FloatArray
    D: FloatArray
    dt: float | None

    def __init__(
        self,
        A: ArrayLike,
        B: ArrayLike,
        C: ArrayLike,
        D: ArrayLike,
        dt: float | None = None,
    ) -> None:
        a = _as_2d_float_array(A, "A")
        b = _as_2d_float_array(B, "B")
        c = _as_2d_float_array(C, "C")
        d = _as_2d_float_array(D, "D")

        n = a.shape[0]
        if a.shape[1] != n:
            raise ValueError("A must be square (n x n).")
        if b.shape[0] != n:
            raise ValueError("B must have shape (n, m) consistent with A.")
        if c.shape[1] != n:
            raise ValueError("C must have shape (p, n) consistent with A.")
        if d.shape != (c.shape[0], b.shape[1]):
            raise ValueError("D must have shape (p, m) consistent with B and C.")
        if dt is not None and dt <= 0.0:
            raise ValueError("dt must be strictly positive when provided.")

        object.__setattr__(self, "A", a)
        object.__setattr__(self, "B", b)
        object.__setattr__(self, "C", c)
        object.__setattr__(self, "D", d)
        object.__setattr__(self, "dt", dt)

    @property
    def nstates(self) -> int:
        return self.A.shape[0]

    @property
    def ninputs(self) -> int:
        return self.B.shape[1]

    @property
    def noutputs(self) -> int:
        return self.C.shape[0]
