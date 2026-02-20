"""Frequency and stability analysis utilities."""

from controlkit.analysis.frequency import bode_plot, frequency_response, nyquist_plot
from controlkit.analysis.stability import damping, is_stable, poles, zeros

__all__ = [
    "frequency_response",
    "bode_plot",
    "nyquist_plot",
    "poles",
    "zeros",
    "is_stable",
    "damping",
]
