# controlkit

`controlkit` is a compact Python package for teaching the fundamentals of linear control systems.

## Scope of v0.1

This first iteration focuses on a small, reliable API for:

- LTI representations:
  - `TransferFunction`
  - `StateSpace`
- Time-domain simulation (state-space):
  - `step_response`
  - `impulse_response`
- Frequency-domain analysis (state-space):
  - `bode_plot`
  - `nyquist_plot`
- Basic plotting helper:
  - `step_plot`
- 2D nonlinear dynamics (`dynviz`):
  - `rk4`, `solve_ivp_wrapper`
  - `phase_portrait_2d`, `nullclines_2d`, `plot_phase_2d`

Dependencies are intentionally minimal: `numpy`, `scipy`, `matplotlib`.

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


## dynviz examples

Run ready-to-use scripts:

```bash
python examples/van_der_pol.py
python examples/lotka_volterra.py
```
