"""Van der Pol oscillator demo for controlkit.dynviz."""

from __future__ import annotations

import numpy as np

from controlkit.dynviz.phase import plot_phase_2d


def vdp(t: float, x: np.ndarray, params: dict[str, float] | None) -> np.ndarray:
    """Van der Pol dynamics in first-order form."""
    mu = 1.0 if params is None else float(params.get("mu", 1.0))
    x1, x2 = x
    dx1 = x2
    dx2 = mu * (1.0 - x1**2) * x2 - x1
    return np.array([dx1, dx2], dtype=float)


if __name__ == "__main__":
    initials = [(-2.0, 0.0), (-0.5, 1.5), (1.0, -1.0), (2.0, 2.0)]
    fig, _ = plot_phase_2d(
        vdp,
        x_range=(-3.0, 3.0),
        y_range=(-3.0, 3.0),
        x0_list=initials,
        t_span=(0.0, 20.0),
        dt=0.02,
        params={"mu": 1.0},
        show_nullclines=True,
    )
    fig.savefig("van_der_pol_phase.png", dpi=160, bbox_inches="tight")
