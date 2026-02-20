"""Canonical tests for time-domain simulation."""

import numpy as np

from controlkit.systems.lti import StateSpace
from controlkit.simulation.time_response import step_response


def test_step_response_first_order_matches_analytic_solution() -> None:
    """For G(s)=1/(s+1), y_step(t)=1-exp(-t)."""
    system = StateSpace(
        A=np.array([[-1.0]]),
        B=np.array([[1.0]]),
        C=np.array([[1.0]]),
        D=np.array([[0.0]]),
    )

    t = np.linspace(0.0, 5.0, 200)
    t_out, y = step_response(system, t)

    y_expected = 1.0 - np.exp(-t_out)
    np.testing.assert_allclose(y, y_expected, rtol=2e-3, atol=2e-3)
