"""Extended Van der Pol phase portrait with nullclines and seeded trajectories."""

from __future__ import annotations

import numpy as np

from controlkit.dynviz.phase import plot_phase_2d


def vdp(t: float, x: np.ndarray, params: dict[str, float] | None) -> np.ndarray:
    mu = 1.0 if params is None else float(params.get("mu", 1.0))
    x1, x2 = x
    return np.array([x2, mu * (1.0 - x1**2) * x2 - x1], dtype=float)


if __name__ == "__main__":
    fig, _ = plot_phase_2d(
        vdp,
        x_range=(-3.0, 3.0),
        y_range=(-3.0, 3.0),
        x0_list=[(-2.0, 0.0), (1.0, 2.0)],
        t_span=(0.0, 20.0),
        dt=0.02,
        params={"mu": 1.0},
        show_nullclines=True,
        seed_trajectories=8,
    )
    fig.savefig("dynviz_vanderpol_phase.png", dpi=160, bbox_inches="tight")
