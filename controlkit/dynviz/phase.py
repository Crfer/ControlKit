"""2D phase portrait construction for teaching nonlinear dynamics."""

from __future__ import annotations

from typing import Any, Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from controlkit.dynviz.ode import rk4


FloatArray = NDArray[np.float64]
ODEFunction = Callable[[float, FloatArray, Any], FloatArray]


def _build_grid(x_range: tuple[float, float], y_range: tuple[float, float], grid: int) -> tuple[FloatArray, FloatArray]:
    if grid < 2:
        raise ValueError("grid must be at least 2.")
    x = np.linspace(float(x_range[0]), float(x_range[1]), grid)
    y = np.linspace(float(y_range[0]), float(y_range[1]), grid)
    if x[0] >= x[-1] or y[0] >= y[-1]:
        raise ValueError("x_range and y_range must be strictly increasing.")
    return np.meshgrid(x, y)


def phase_portrait_2d(
    f: ODEFunction,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    params: Any = None,
    grid: int = 25,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Compute phase portrait vector field over a rectangular 2D grid."""
    xx, yy = _build_grid(x_range, y_range, grid)
    u = np.zeros_like(xx)
    v = np.zeros_like(yy)

    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            state = np.array([xx[i, j], yy[i, j]], dtype=float)
            dx = np.asarray(f(0.0, state, params), dtype=float).reshape(-1)
            if dx.size != 2:
                raise ValueError("f must return a 2D derivative vector.")
            u[i, j], v[i, j] = dx[0], dx[1]

    return xx, yy, u, v


def nullclines_2d(
    f: ODEFunction,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    params: Any = None,
    grid: int = 200,
) -> tuple[list[FloatArray], list[FloatArray]]:
    """Approximate 2D nullclines via contour extraction on a dense grid.

    Returns
    -------
    dx_nullclines, dy_nullclines:
        Lists of line segments, each with shape ``(n_points, 2)``.
    """
    xx, yy, u, v = phase_portrait_2d(f, x_range, y_range, params=params, grid=grid)

    fig, ax = plt.subplots()
    c_dx = ax.contour(xx, yy, u, levels=[0.0])
    c_dy = ax.contour(xx, yy, v, levels=[0.0])

    dx_lines = [np.asarray(path.vertices, dtype=float) for path in c_dx.get_paths()]
    dy_lines = [np.asarray(path.vertices, dtype=float) for path in c_dy.get_paths()]

    plt.close(fig)
    return dx_lines, dy_lines


def plot_phase_2d(
    f: ODEFunction,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    x0_list: Iterable[FloatArray | list[float] | tuple[float, float]],
    t_span: tuple[float, float] = (0.0, 20.0),
    dt: float = 0.02,
    params: Any = None,
    grid: int = 25,
    show_nullclines: bool = True,
):
    """Plot 2D phase portrait with vector field and trajectories."""
    xx, yy, u, v = phase_portrait_2d(f, x_range, y_range, params=params, grid=grid)

    fig, ax = plt.subplots()
    ax.quiver(xx, yy, u, v, alpha=0.7)

    if show_nullclines:
        dx_lines, dy_lines = nullclines_2d(f, x_range, y_range, params=params)
        for idx, line in enumerate(dx_lines):
            label = "dx/dt = 0" if idx == 0 else None
            ax.plot(line[:, 0], line[:, 1], "r-", lw=1.4, label=label)
        for idx, line in enumerate(dy_lines):
            label = "dy/dt = 0" if idx == 0 else None
            ax.plot(line[:, 0], line[:, 1], "b-", lw=1.4, label=label)

    t0, tf = t_span
    for x0 in x0_list:
        _, x = rk4(f, t0=t0, x0=x0, tf=tf, dt=dt, params=params)
        ax.plot(x[:, 0], x[:, 1], lw=1.2)
        ax.plot([x[0, 0]], [x[0, 1]], "ko", ms=3)

    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("2D Phase Portrait")
    ax.grid(True, ls=":")
    if show_nullclines:
        ax.legend(loc="best")

    return fig, ax
