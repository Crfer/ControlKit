"""Canonical tests for frequency-domain analysis."""

import numpy as np

from controlkit.analysis.frequency import frequency_response
from controlkit.systems.lti import StateSpace


def test_bode_magnitude_phase_match_first_order_low_pass_at_w1() -> None:
    """For G(s)=1/(s+1), |G(j1)|=1/sqrt(2), phase=-pi/4."""
    system = StateSpace(
        A=np.array([[-1.0]]),
        B=np.array([[1.0]]),
        C=np.array([[1.0]]),
        D=np.array([[0.0]]),
    )

    w = np.array([1.0])
    _, mag, phase = frequency_response(system, w)

    np.testing.assert_allclose(mag[0], 1.0 / np.sqrt(2.0), rtol=2e-3, atol=1e-5)
    np.testing.assert_allclose(phase[0], -np.pi / 4.0, rtol=2e-3, atol=1e-5)
