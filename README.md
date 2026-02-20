# controlkit

`controlkit` is a compact educational Python package for introductory control and 2D dynamical systems.

## Scope (v0.1)

### Linear systems (LTI)
- `TransferFunction`
- `StateSpace`
- Time responses for state-space SISO:
  - `step_response`
  - `impulse_response`
- Frequency analysis for state-space SISO:
  - `frequency_response`
  - `bode_plot`
  - `nyquist_plot`
- Discretization helpers:
  - `c2d(..., method="zoh")`
  - `c2d(..., method="tustin")`

### Nonlinear 2D dynamics (`dynviz`)
- ODE integration:
  - `rk4`
  - `solve_ivp_wrapper`
- Phase-plane utilities:
  - `phase_portrait_2d`
  - `nullclines_2d`
  - `plot_phase_2d`

## Dependencies

Only:
- `numpy`
- `scipy`
- `matplotlib`
- `pytest` (dev/testing)

## Installation

```bash
pip install .
```

For development/tests:

```bash
pip install -e .[dev]
```

## Quick example

```python
import numpy as np
from controlkit import StateSpace
from controlkit.simulation.time_response import step_response
from controlkit.analysis.frequency import bode_plot

# First-order low-pass: G(s) = 1 / (s + 1)
A = np.array([[-1.0]])
B = np.array([[1.0]])
C = np.array([[1.0]])
D = np.array([[0.0]])
sys = StateSpace(A, B, C, D)

t = np.linspace(0.0, 5.0, 200)
t_out, y = step_response(sys, t)

w = np.logspace(-2, 2, 200)
fig, axes = bode_plot(sys, w)
```

## Philosophy

- Keep API small and explicit.
- Prefer clear error messages over implicit behavior.
- Prioritize reproducible educational examples.

## License

MIT License. See `LICENSE`.
