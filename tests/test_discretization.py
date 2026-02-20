"""Tests for c2d/d2c helpers."""

import numpy as np

from controlkit.systems.discretization import c2d, d2c
from controlkit.systems.lti import StateSpace


def test_c2d_tustin_d2c_tustin_roundtrip_first_order() -> None:
    sys_c = StateSpace([[-2.0]], [[1.0]], [[1.0]], [[0.0]])

    sys_d = c2d(sys_c, dt=0.05, method="tustin")
    sys_c_hat = d2c(sys_d, method="tustin")

    np.testing.assert_allclose(sys_c_hat.A, sys_c.A, rtol=3e-2, atol=1e-3)
    np.testing.assert_allclose(sys_c_hat.B, sys_c.B, rtol=3e-2, atol=1e-3)
    np.testing.assert_allclose(sys_c_hat.C, sys_c.C, rtol=3e-2, atol=1e-3)
