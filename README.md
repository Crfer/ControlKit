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

For development:

```bash
pip install -e .[dev]
```

## Minimal example (LTI)

```python
import numpy as np
from controlkit import StateSpace
from controlkit.simulation.time_response import step_response

A = np.array([[-1.0]])
B = np.array([[1.0]])
C = np.array([[1.0]])
D = np.array([[0.0]])
sys = StateSpace(A, B, C, D)

t = np.linspace(0.0, 5.0, 200)
t_out, y = step_response(sys, t)
```

## dynviz examples

```bash
python examples/van_der_pol.py
python examples/lotka_volterra.py
```

Both scripts generate a phase-portrait figure in the current directory.

## Project principles

- Small, explicit API.
- Clear errors and basic input validation.
- Reproducible teaching-oriented defaults.

## License

MIT. See [`LICENSE`](LICENSE).
