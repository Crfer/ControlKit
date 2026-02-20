"""Tests for dynviz phase utilities."""

import numpy as np

from controlkit.dynviz.phase import nullclines_2d, phase_portrait_2d


def linear_center(t: float, x: np.ndarray, params: None) -> np.ndarray:
    _ = t, params
    return np.array([x[1], -x[0]], dtype=float)


def test_phase_portrait_shapes() -> None:
    xx, yy, u, v = phase_portrait_2d(linear_center, (-1.0, 1.0), (-2.0, 2.0), grid=20)
    assert xx.shape == yy.shape == u.shape == v.shape == (20, 20)


def test_nullclines_return_curve_component_lists() -> None:
    dx_lines, dy_lines = nullclines_2d(linear_center, (-1.0, 1.0), (-1.0, 1.0), grid=60)
    assert isinstance(dx_lines, list)
    assert isinstance(dy_lines, list)
    assert len(dx_lines) >= 1
    assert len(dy_lines) >= 1
    assert dx_lines[0].shape[1] == 2
    assert dy_lines[0].shape[1] == 2
