# controlkit

`controlkit` is a compact educational Python package for introductory control and 2D dynamical systems.

## v0.2 — new capabilities

- LTI stability helpers: `poles`, `zeros`, `is_stable`, `damping`.
- Educational PID controller with saturation and clamp anti-windup.
- Discretization round-trip utilities: `c2d` (`zoh`, `tustin`) and `d2c` (`tustin`).
- DynViz improvements: connected-component nullclines and automatic boundary trajectory seeds.

## Scope

### Linear systems (LTI)
- `TransferFunction`
- `StateSpace`
- Time responses (SISO SS): `step_response`, `impulse_response`
- Frequency analysis (SISO SS): `frequency_response`, `bode_plot`, `nyquist_plot`
- Stability: `poles`, `zeros`, `is_stable`, `damping`

### Control
- `PID` controller (`kp`, `ki`, `kd`, `dt`, bounds, anti-windup clamp)

### Nonlinear 2D dynamics (`dynviz`)
- ODE integration: `rk4`, `solve_ivp_wrapper`
- Phase-plane utilities: `phase_portrait_2d`, `nullclines_2d`, `plot_phase_2d`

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

## Run examples

```bash
python examples/van_der_pol.py
python examples/lotka_volterra.py
python examples/dynviz_vanderpol_phase.py
python examples/pid_first_order.py
```

## Minimal API example

```python
import numpy as np
from controlkit import PID, StateSpace, is_stable, poles

sys = StateSpace([[-1.0]], [[1.0]], [[1.0]], [[0.0]])
print(poles(sys), is_stable(sys))

pid = PID(kp=2.0, ki=1.0, kd=0.05, dt=0.01, umin=-2.0, umax=2.0)
u = pid.update(0.3)
```

## License

MIT. See [`LICENSE`](LICENSE).
