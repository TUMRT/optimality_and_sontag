"""Magnetic levitation with physical states ``[s, v, i]`` and voltage input.

The downward air gap ``s`` is in metres, velocity ``v = ds/dt`` in m/s,
current ``i`` in amperes and applied voltage in volts. Equations and fit
coefficients follow ``docs/model.md`` (Zhang, Mogler and Kotyczka, 2026,
https://doi.org/10.1515/auto-2026-0038).

The fitted inductance has a pole near 0.01104738 A. Use the branch above
that pole with s > 0, finite constitutive functions, positive differential
inductance D and L_s' < 0. The physical ODE accepts unrestricted voltages,
as in the main experiment.
"""

from dataclasses import dataclass

import numpy as np
import sympy as sp


MASS = 0.0859
GRAVITY = 9.81
RESISTANCE = 2.12
VOLTAGE_LIMITS = (0.0, 10.0)
DEFAULT_REFERENCE_GAP = 0.012

# Coefficients in ascending powers of current (A) or gap (m).
COEFFICIENTS = (
    (-0.0589, 3.71, 0.0162, -0.432, 0.0615),
    (-0.751, 68.0, -1.74, -6.84, 1.0),
    (55.7, 1.48e4, 4.46e4, 3.92e7),
)
EXACT_COEFFICIENTS = tuple(
    tuple(sp.Rational(str(value)) for value in row) for row in COEFFICIENTS
)
# Unique positive real root of the current-dependent denominator b(i).
CURRENT_FIT_POLE = 0.011047375952059238


@dataclass(frozen=True)
class DesignModel:
    """Control-affine error model, cost weights and physical equilibrium."""

    states: tuple
    f: sp.Matrix
    G: sp.Matrix
    Q: sp.Matrix
    R: sp.Matrix
    reference: np.ndarray
    reference_voltage: float

    @property
    def x(self):
        """Column of state symbols for symbolic matrix expressions."""
        return sp.Matrix(self.states)

    @property
    def origin(self):
        """Substitution corresponding to the desired equilibrium."""
        return dict.fromkeys(self.states, 0)


def mag_lev_model(reference_gap=DEFAULT_REFERENCE_GAP, Q=None, R=None):
    """Return the original nonlinear plant in equilibrium-error coordinates.

    States are ``[s - s_*, v, i - i_*]`` and the input is ``u - u_*``.
    Obtain the physical reference and voltage offset with
    :func:`mag_lev_equilibrium`. For simulation, add that voltage offset to
    controller output before calling :func:`mag_lev_ode`.

    The benchmark uses Q = I3 and R = [1]. Recompute the feedback after
    changing the reference or weights.
    """
    reference, voltage = _symbolic_equilibrium(reference_gap)
    errors = sp.symbols("e_s e_v e_i", real=True)
    e_s, e_v, e_i = errors
    s, i = reference[0] + e_s, reference[2] + e_i
    mass, gravity, resistance = map(sp.Rational, map(str, (MASS, GRAVITY, RESISTANCE)))
    _, differential, gap_prime, _ = inductance_terms(s, i, EXACT_COEFFICIENTS)
    # x_dot = f(x) + G(x) u. The equilibrium voltage cancels r i_*.
    f = sp.Matrix([
        e_v,
        gravity + gap_prime * i**2 / (2 * mass),
        (-resistance * e_i - i * gap_prime * e_v) / differential,
    ])
    G = sp.Matrix([0, 0, 1 / differential])
    return DesignModel(
        states=errors,
        f=f,
        G=G,
        Q=sp.eye(3) if Q is None else sp.Matrix(Q),
        R=sp.eye(1) if R is None else sp.Matrix(R),
        reference=np.asarray(reference, dtype=float).reshape(3),
        reference_voltage=float(voltage),
    )


def _polynomial(coefficients, argument):
    value = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        value = value * argument + coefficient
    return value


def _gap_terms(s, coefficients):
    _, a1, a2, a3 = coefficients
    c = _polynomial(coefficients, s)
    c_prime = a1 + 2 * a2 * s + 3 * a3 * s**2
    c_second = 2 * a2 + 6 * a3 * s
    return 1 / c, -c_prime / c**2, (2 * c_prime**2 - c * c_second) / c**3


def inductance_terms(s, i, coefficients=COEFFICIENTS):
    """Shared numerical/symbolic L, D, L_s' and L_s'' expressions."""
    p, q, a = coefficients
    n, b = _polynomial(p, i), _polynomial(q, i)
    n_prime = _polynomial(tuple(k * p[k] for k in range(1, 5)), i)
    b_prime = _polynomial(tuple(k * q[k] for k in range(1, 5)), i)
    gap_inductance, gap_prime, gap_second = _gap_terms(s, a)
    inductance = n / b + gap_inductance
    differential = inductance + i * (n_prime * b - n * b_prime) / b**2
    return inductance, differential, gap_prime, gap_second


def _finite_scalar(value, name):
    values = np.asarray(value, dtype=float)
    if values.size != 1 or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a finite scalar")
    return float(values.item())


def _regular_inductance(s, i):
    if not np.isfinite(s) or s <= 0 or not np.isfinite(i) or i <= CURRENT_FIT_POLE:
        raise ValueError("magnetic levitation requires positive gap and current above the fit pole")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        terms = inductance_terms(np.float64(s), np.float64(i), COEFFICIENTS)
    if not np.all(np.isfinite(terms)) or terms[1] <= 0 or terms[2] >= 0:
        raise ValueError(
            "outside the regular inductance domain: require finite L, D > 0 and L_s' < 0"
        )
    return terms


def mag_lev_ode(t, x, u):
    """Evaluate physical ``[s, v, i]`` dynamics at actual applied voltage u.

    ``u`` can be a scalar or a size-one array. The returned derivative has
    shape (3,). Invalid states raise ValueError. Voltages outside the
    experimental 0--10 V limits are evaluated without saturation.
    """
    state = np.asarray(x, dtype=float)
    if state.shape not in ((3,), (3, 1)) or not np.all(np.isfinite(state)):
        raise ValueError(
            "state must be finite with shape (3,) or (3, 1), ordered [s, v, i]"
        )
    s, v, i = state.reshape(3)
    voltage = _finite_scalar(u, "voltage")
    _, differential, gap_prime, _ = _regular_inductance(s, i)
    return np.array([
        v,
        GRAVITY + gap_prime * i**2 / (2 * MASS),
        (voltage - RESISTANCE * i - i * gap_prime * v) / differential,
    ])


def _symbolic_equilibrium(reference_gap):
    gap = _finite_scalar(reference_gap, "reference gap")
    if gap <= 0:
        raise ValueError("reference gap must be positive")
    s = sp.Rational(str(gap))
    mass, gravity, resistance = map(sp.Rational, map(str, (MASS, GRAVITY, RESISTANCE)))
    _, gap_prime, _ = _gap_terms(s, EXACT_COEFFICIENTS[2])
    current = sp.sqrt(-2 * mass * gravity / gap_prime)
    _regular_inductance(gap, float(current))
    return sp.Matrix([s, 0, current]), resistance * current


def mag_lev_equilibrium(reference_gap=DEFAULT_REFERENCE_GAP):
    """Return ``(physical_state, applied_voltage)`` on the positive-current branch.

    The default 12 mm gap gives about 2.203769 A and 4.671990 V. Equilibria
    satisfy the unconstrained ODE. Check the returned voltage against the
    actuator limits when choosing a reference for a constrained experiment.
    """
    reference, voltage = _symbolic_equilibrium(reference_gap)
    return np.asarray(reference, dtype=float).reshape(3), float(voltage)


def mag_lev_flat_reconstruction(y, y_dot, y_ddot, y_dddot):
    """Reconstruct ``(physical_state, applied_voltage)`` from the flat output s.

    The positive-current chart requires y > 0, y_ddot < g and the regular
    inductance domain. The computed voltage is unrestricted. Check it against
    the actuator limits separately when constructing feasible trajectories.
    """
    s, v, acceleration, jerk = (
        _finite_scalar(value, name) for value, name in
        zip((y, y_dot, y_ddot, y_dddot), ("y", "y_dot", "y_ddot", "y_dddot"))
    )
    if s <= 0 or acceleration >= GRAVITY:
        raise ValueError("flat reconstruction requires y > 0 and y_ddot < g")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        _, gap_prime, _ = _gap_terms(np.float64(s), COEFFICIENTS[2])
        current = np.sqrt(2 * MASS * (acceleration - GRAVITY) / gap_prime)
    _, differential, gap_prime, gap_second = _regular_inductance(s, current)
    voltage = (RESISTANCE * current + current * gap_prime * v
               + differential / (gap_prime * current)
               * (MASS * jerk - gap_second * v * current**2 / 2))
    return np.array([s, v, current]), _finite_scalar(voltage, "reconstructed voltage")
