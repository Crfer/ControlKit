"""Minimal PID controller for educational simulations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PID:
    """PID controller with optional discrete-time step and clamp anti-windup."""

    kp: float
    ki: float
    kd: float
    dt: float | None = None
    umin: float | None = None
    umax: float | None = None
    anti_windup: str = "clamp"
    alpha: float = 1.0

    def __post_init__(self) -> None:
        if self.dt is not None and self.dt <= 0.0:
            raise ValueError("dt must be strictly positive when provided.")
        if self.umin is not None and self.umax is not None and self.umin > self.umax:
            raise ValueError("umin must be <= umax.")
        if self.anti_windup not in {"clamp"}:
            raise ValueError("anti_windup must be 'clamp'.")
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError("alpha must be in [0, 1].")
        self.reset()

    def reset(self) -> None:
        """Reset controller memory."""
        self._integral = 0.0
        self._prev_error = 0.0
        self._d_filt = 0.0

    def _saturate(self, u: float) -> float:
        if self.umin is not None:
            u = max(self.umin, u)
        if self.umax is not None:
            u = min(self.umax, u)
        return u

    def update(self, e: float) -> float:
        """Update control output for current error ``e``."""
        if self.dt is None:
            u = self.kp * e + self.ki * self._integral + self.kd * (e - self._prev_error)
            u_sat = self._saturate(u)
            self._prev_error = e
            return u_sat

        dt = self.dt
        d_raw = (e - self._prev_error) / dt
        self._d_filt = self.alpha * d_raw + (1.0 - self.alpha) * self._d_filt

        integral_candidate = self._integral + e * dt
        u_unsat = self.kp * e + self.ki * integral_candidate + self.kd * self._d_filt
        u_sat = self._saturate(u_unsat)

        if self.anti_windup == "clamp" and u_sat != u_unsat:
            self._integral = self._integral
        else:
            self._integral = integral_candidate

        self._prev_error = e
        return u_sat
