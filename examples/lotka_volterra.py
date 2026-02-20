"""Lotka-Volterra predator-prey demo for controlkit.dynviz."""

from __future__ import annotations

import numpy as np

from controlkit.dynviz.phase import plot_phase_2d


def lotka_volterra(t: float, x: np.ndarray, params: dict[str, float] | None) -> np.ndarray:
    """Predator-prey dynamics in 2D."""
    p = params or {}
    alpha = float(p.get("alpha", 1.1))
    beta = float(p.get("beta", 0.4))
    delta = float(p.get("delta", 0.1))
    gamma = float(p.get("gamma", 0.4))

    prey, pred = x
    d_prey = alpha * prey - beta * prey * pred
    d_pred = delta * prey * pred - gamma * pred
    return np.array([d_prey, d_pred], dtype=float)


if __name__ == "__main__":
    initials = [(0.5, 0.8), (1.0, 1.0), (2.0, 0.6), (2.5, 1.5)]
    fig, _ = plot_phase_2d(
        lotka_volterra,
        x_range=(0.0, 4.0),
        y_range=(0.0, 4.0),
        x0_list=initials,
        t_span=(0.0, 25.0),
        dt=0.02,
        show_nullclines=True,
    )
    fig.savefig("lotka_volterra_phase.png", dpi=160, bbox_inches="tight")
