"""PID control demo on a first-order plant x_dot = -x + u."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from controlkit.controllers import PID


def simulate_pid_first_order(
    kp: float = 2.0,
    ki: float = 1.0,
    kd: float = 0.05,
    dt: float = 0.01,
    tf: float = 8.0,
    r: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-loop simulation for a first-order plant."""
    t = np.arange(0.0, tf + dt, dt)
    x = np.zeros_like(t)
    u = np.zeros_like(t)

    pid = PID(kp=kp, ki=ki, kd=kd, dt=dt, umin=-2.0, umax=2.0, anti_windup="clamp", alpha=0.4)

    for k in range(t.size - 1):
        e = r - x[k]
        u[k] = pid.update(e)
        x_dot = -x[k] + u[k]
        x[k + 1] = x[k] + dt * x_dot

    u[-1] = u[-2]
    return t, x, u


if __name__ == "__main__":
    t, y, u = simulate_pid_first_order()

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(t, y, label="y")
    ax1.plot(t, np.ones_like(t), "k--", label="r")
    ax1.set_ylabel("Output")
    ax1.grid(True, ls=":")
    ax1.legend()

    ax2.plot(t, u, label="u", color="tab:orange")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Control")
    ax2.grid(True, ls=":")
    ax2.legend()

    fig.suptitle("PID tracking on first-order plant")
    fig.savefig("pid_first_order.png", dpi=160, bbox_inches="tight")
