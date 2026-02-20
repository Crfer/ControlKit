"""Tests for basic poles/zeros/stability analysis utilities."""

import numpy as np

from controlkit.analysis.stability import is_stable, poles
from controlkit.systems.lti import StateSpace, TransferFunction


def test_poles_known_first_and_second_order_transfer_functions() -> None:
    tf1 = TransferFunction([1.0], [1.0, 2.0])
    p1 = np.sort_complex(poles(tf1))
    np.testing.assert_allclose(p1, np.array([-2.0 + 0j]))

    tf2 = TransferFunction([1.0], [1.0, 2.0, 2.0])
    p2 = np.sort_complex(poles(tf2))
    expected = np.sort_complex(np.array([-1.0 + 1.0j, -1.0 - 1.0j]))
    np.testing.assert_allclose(p2, expected)


def test_is_stable_continuous_and_discrete_boundary_cases() -> None:
    # Continuous stable: Re(p) < 0
    sys_c_stable = StateSpace([[-1.0]], [[1.0]], [[1.0]], [[0.0]])
    assert is_stable(sys_c_stable)

    # Continuous boundary: pole at 0 is not asymptotically stable
    sys_c_boundary = StateSpace([[0.0]], [[1.0]], [[1.0]], [[0.0]])
    assert not is_stable(sys_c_boundary)

    # Discrete stable: |p| < 1
    sys_d_stable = StateSpace([[0.8]], [[1.0]], [[1.0]], [[0.0]], dt=0.1)
    assert is_stable(sys_d_stable)

    # Discrete boundary: |p| == 1 not asymptotically stable
    sys_d_boundary = StateSpace([[1.0]], [[1.0]], [[1.0]], [[0.0]], dt=0.1)
    assert not is_stable(sys_d_boundary)
