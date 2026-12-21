# On Optimality and Design Using Sontag's Formula

Companion software for the paper _On Optimality and Design Using Sontag's Formula_ by **Boris Lohmann and Joscha F. Bongard**.

This is a simple set of Python functionality for designing and implementing Sontag-type (and related) controllers symbolically, with a simulation benchmark on a magnetic levitation system. This software Can be used to reproduce and inspect the paper's plots, as well as inspire new designs or applications by offering modular functionality.

[**Read about the eight compared controller designs**](controllers.py) ·
[**Reproduce the figures**](#reproduce-the-figures) ·
[**Explore numerical conditioning**](studies/conditioning/readme.md)

## Quick start

If NumPy and Matplotlib are already installed, you can redraw the paper
panels immediately with `python reproduce.py --plot-only`.

For the full simulation, run the following commands in this directory. The reference
environment uses CPython 3.10. The software includes the plant coefficients and the data for all
three paper panels. No other repository, TeX installation or notebook is needed.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --plot-only
```

On Windows, create the environment with `py -3.10 -m venv .venv` and activate
it in PowerShell with `.venv\Scripts\Activate.ps1`.

Open `results/maglev_recovery_slice.pdf` to see the first panel.
Run **`python reproduce.py`** to synthesize the controllers and simulate the
experiment from scratch.

## Construct a controller

[controllers.py](controllers.py) follows the four steps of the paper's design
algorithm. Run `python controllers.py` to print the Riccati quadratic and
evaluate all eight voltage commands at a gap of 13 mm.

### 1. Specify the plant and weights

The nonlinear dynamics are $\dot x=f(x)+G(x)u$. The state
$x=(s-s^*,v,i-i^*)^\top$ and input $u=u_c-u_c^*$ are **deviations from
equilibrium**. The gap is in metres. The equilibrium at 12 mm has
$i^*\approx2.20377$ A and $u_c^*\approx4.67199$ V. The
[model note](docs/model.md) gives the physical equations, units, parameter
values and the domain of the rational inductance fit.

The following Python blocks run in sequence.

```python
import sympy as sp

from maglev.model import mag_lev_model
from maglev.riccati import linearize, solve_riccati

model = mag_lev_model(reference_gap=0.012, Q=sp.eye(3), R=sp.eye(1))
x = model.x
A, B = linearize(model)
P = solve_riccati(A, B, model.Q, model.R)
K = model.R.LUsolve(B.T * P)
```

### 2. Choose a CLF candidate

```python
from maglev.albrekht import albrekht_clf
from maglev.feedback_linearization import feedback_linearization

V2 = sp.expand((x.T * P * x)[0] / 2)
fl = feedback_linearization(model, P)
V_FL = fl.value

V = albrekht_clf(model, P, max_degree=6)
V4, V6 = V[4], V[6]
```

All four candidates share the Hessian $P$ at the equilibrium.

- **Riccati quadratic** $V_2$ is the value function of the linearized LQR problem.
- **Feedback linearization (FL)** uses the coordinates $z=\Phi(x)=(s-s^*,v,\dot v)^\top$.
  With $T=D\Phi(0)$ the pullback is
  $V_{\mathrm{FL}}=\tfrac12\Phi^\top T^{-\top}PT^{-1}\Phi$.
  Direct FL uses the same coordinates to prescribe the third derivative of the gap.
- **Al'brekht's method** cancels the Hamilton–Jacobi–Bellman residual one degree
  at a time. Each $v_k$ is homogeneous of total degree $k$, including mixed
  monomials. Thus $V_4=V_2+v_3+v_4$ and $V_6=V_4+v_5+v_6$.
  The recursion uses diagonal Riccati scaling internally and returns the
  polynomials in the original error coordinates.

### 3. Differentiate once

```python
from maglev.feedback import feedback_terms, gradient, sontag

terms = feedback_terms(model, V4)
```

For MagLev's single input, [feedback.py](maglev/feedback.py) computes

$$
a=\nabla V^\top f,\qquad b=\nabla V^\top G,\qquad
q=x^\top Qx,\qquad w=R^{-1}b,\qquad d=bw.
$$

Both laws use the original nonlinear $f$ and $G$. Taylor truncation enters
only in the construction of the polynomial candidates.

### 4. Choose the feedback law

```python
from maglev.numerics import compile_feedback

law_s = sontag(terms)
law_g = gradient(terms)
u_s = compile_feedback(model, law_s)
u_g = compile_feedback(model, law_g)

error = [0.001, 0.0, 0.0]  # 13 mm gap, zero speed, equilibrium current
print(model.reference_voltage + u_s(error))  # about 5.83872 V
print(model.reference_voltage + u_g(error))  # about 5.83909 V
```

Both laws apply $u=-\lambda w$. Gradient feedback sets $\lambda=1$.
For $b\ne0$, Sontag's formula sets

$$
\lambda=\frac{a+\sqrt{a^2+qd}}{d}.
$$

At $b=0$ the symbolic law returns zero. Away from equilibrium the CLF condition
then requires $a<0$. The numerical Sontag evaluator flags a violation as a
controller failure. For negative $a$ it uses the equivalent expression
$q/(\sqrt{a^2+qd}-a)$ to avoid cancellation.

Inspect `law_s.expression` for the SymPy expression or `terms.b` for its
input derivative. To try your own candidate, change just the argument of
`feedback_terms`. For example, `feedback_terms(model, V2 + 1000*x[0]**4)`
preserves the local Hessian. Establishing where the candidate satisfies the
CLF condition remains a separate mathematical question.

To run the example from the introduction, keep the same `terms` and compare
the two controllers at 20.20 mm.

```python
from maglev.simulation import STATUS, simulate

for name, control in [("Sontag", u_s), ("Gradient", u_g)]:
    result = simulate(model, control, gaps=[0.02020])
    print(name, STATUS[result["status"][0]], result["stable"][0])
# Sontag contact False
# Gradient completed True
```

## Reproduce the figures

| Command | What it does |
|---|---|
| `python reproduce.py --plot-only` | Redraw all three panels from the checksummed publication data |
| `python reproduce.py --quick` | Simulate five gaps per controller and check 40 full-horizon probes |
| `python reproduce.py` | Simulate all 21,600 initial conditions, compare with the archive and draw the panels |
| `python reproduce.py --plot-only --reduced` | Also draw a second set omitting the two degree-6 curves |

On the development laptop the quick check took about 40 seconds and the full
sweep about two minutes. Use `--output results/my-run` to keep different runs
separate. By default the figures and `summary.csv` go into `results/`.

| Panel | File | What to look for |
|---|---|---|
| (a) | `maglev_recovery_slice.pdf` | Continuous stretches of recovered samples and isolated successes |
| (b) | `maglev_cost_overview.pdf` | Cost ratios over the full range on a logarithmic scale |
| (c) | `maglev_cost_detail.pdf` | Small differences around the reference cost |

<p align="center">
  <img src="docs/recovery.png" width="460" alt="Recovered initial gaps for eight controllers. Sontag-FL-CLF has the widest interval containing 12 mm.">
</p>

The solid segments span consecutive recovered gaps containing the 12 mm
equilibrium. Dots mark other recovered samples. These are empirical results
on a one-dimensional slice of initial states. They do not certify a region
of attraction.

| # | Controller | Connected interval in the publication data |
|---:|---|---:|
| 1 | LQR | 2.50–23.70 mm |
| 2 | Quadratic Sontag | 0.20–38.00 mm |
| 3 | Sontag-FL-CLF | 2.90–128.75 mm |
| 4 | Direct FL | 3.65–78.10 mm |
| 5 | Sontag, $N=4$ | 1.50–20.15 mm |
| 6 | Gradient, $N=4$ | 2.90–26.05 mm |
| 7 | Sontag, $N=6$ | 2.15–24.75 mm |
| 8 | Gradient, $N=6$ | 2.25–22.60 mm |

### Experiment and cost

Each run starts from $[s_0,0,i^*]$ with $s_0$ between 0.05 and 135 mm in
0.05 mm steps. The controller holds the unrestricted coil voltage constant
for 1 ms. The nonlinear plant takes two 0.5 ms RK4 steps per hold. A run
recovers if it completes 2 s and stays within 10 µm, 1 mm/s and 1 mA of
the setpoint at every RK4 endpoint in the final 0.1 s.

Contact, exit from the regular model branch, invalid feedback and nonfinite
values end a run. Additional computational limits are 1 m gap, 100 m/s speed
and 1,000 A current. An incomplete run has no full-horizon cost.

With $h=1$ ms, the left-endpoint cost is

$$
J_{T,h}=\frac{h}{2}\sum_{k=0}^{T/h-1}
\left(x_k^\top Qx_k+u_k^\top Ru_k\right).
$$

Design 3 has the widest connected recovery interval and provides the fixed
denominator in both cost panels. A ratio is plotted where both designs
recover. At 12 mm both costs vanish, so an open circle at one denotes the
local limit. At 20 mm, Sontag $N=6$ achieves a ratio of about 0.958.

### Numerical reproducibility

The two plotting paths share [one renderer](maglev/plotting.py).
`--plot-only` reads [the original samples](data/paper_results.npz) after
checking their [recorded checksum](data/paper_results.json). Small font
placement differences are possible across Matplotlib versions. At 240 dpi
the recovery panel matched the manuscript pixel for pixel with Matplotlib
3.10.3, and both cost panels matched with 3.11.2. To reproduce the latter
typesetting, run `python reproduce.py --plot-only --output results/cost-panels`
in a separate environment with NumPy and Matplotlib 3.11.2. The plotting
command needs only those two packages.

A fresh run writes raw arrays to `simulation.npz` and records every difference
from the publication data in `differences.csv`. The comparison requires the
same connected masks and matching costs throughout those intervals
(relative tolerance $10^{-7}$, absolute tolerance $10^{-12}$).
Floating-point differences can alter isolated recoveries or which stopping
condition triggers first. For example, the original and refactored programs
both stopped at the current-branch guard for Quadratic Sontag at 40 mm on the
test machine. The publication run recorded contact. Both runs failed to recover.

For the unrestricted sweep on this machine, all eight connected intervals
and their costs matched the publication data. Outside them, 25 of the
21,600 recovery flags differed, all for Quadratic Sontag. The original and
refactored implementations gave the same classifications on this machine.

Use `python reproduce.py --strict` to require matching outcomes and costs
over the **entire** grid, including isolated samples and stop codes. This
option exits with an error on the differences just described.
The quick check compares completion, recovery, clipping and costs at five
gaps. It prints any changes in stopping reason. Add `--strict` to require
identical codes there too.

## Numerical conditioning of Al'brekht's method

Why can the unscaled degree-6 solve issue a conditioning warning while
still giving accurate coefficients? The [standalone study](studies/conditioning/readme.md)
compares physical and diagonally scaled recursions with a 160-bit reference.
It plots the condition estimate, the measured error in a common monomial
basis and the coefficient magnitude.

```sh
python -m studies.conditioning.run --plot-only
python -m studies.conditioning.run
python -m studies.conditioning.run --full
```

The first command draws the included table. The second runs through degree
12. The full study attempts degree 200 in double precision and computes a
high-precision reference through degree 52. It saves checkpoints and can
resume after interruption. The study note documents where this reconstructed
calculation differs from the draft manuscript.

## Further experiments

| Command | Question |
|---|---|
| `python -m studies.supplementary.trajectories` | How do the degree-4 laws differ at 20.20 mm? Use `--gap-mm 20` to change the initial gap. |
| `python -m studies.supplementary.voltage_limits` | What changes when the supply clips the physical voltage to 0–10 V? |
| `python -m studies.supplementary.validation` | How sensitive is the upper Direct FL endpoint to the RK4 step size? |
| `python -m studies.supplementary.validation --full --adaptive` | Where are the refined boundaries, and do independent DOP853 replays of selected cases agree? |

Each study writes its own subdirectory under `results/`. The voltage-limited
comparison uses LQR as its cost reference. The adaptive replays integrate
the physical-state ODE and keep the 1 ms input hold.

## Code and tests

Start in [controllers.py](controllers.py) for design and [reproduce.py](reproduce.py)
for the experiment. The [maglev](maglev/) package separates the
[plant](maglev/model.py), [Riccati equation](maglev/riccati.py),
[FL construction](maglev/feedback_linearization.py), [Al'brekht recursion](maglev/albrekht.py),
[symbolic laws](maglev/feedback.py), [numerical evaluation](maglev/numerics.py)
and [held-input simulation](maglev/simulation.py).

```sh
python -m pip install pytest
python -m pytest -q
```

The [tests](tests/) cover plant identities, the common local LQR gain,
homogeneous HJB cancellation, agreement between symbolic and numerical laws,
integration and stopping rules, archived results, PDF rendering and the
high-precision recursion.

## Citation

If you use this software, please cite Boris Lohmann and Joscha F. Bongard,
*On Optimality and Design Using Sontag's Formula*.
The [model note](docs/model.md) identifies the source of the MagLev model
and its fitted parameters.

## AI-Disclosure

This software builds on the [public, hand-written Python implementation](https://github.com/TUMRT/locally_optimal_sontag_type_control)
accompanying Joscha F. Bongard and Boris Lohmann,
[*Control Lyapunov Functions for Optimality in Sontag-Type Control*](https://doi.org/10.23919/ECC65951.2025.11186824),
European Control Conference, 2025.

OpenAI's GPT-6 Astra, GPT-6.2 Astra and GPT-6.3 Astra assisted with software
development, numerical investigations, refactoring and documentation.
