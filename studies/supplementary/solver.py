"""Independent DOP853 replay in physical coordinates, with voltage held constant.

The adaptive solver restarts at each feedback update. Internal trial stages can
cross a boundary while locating an event. Only the trajectory up to the first
event is retained. A numerical stop near the current pole cannot establish a
physical crossing of that singularity.
"""

import numpy as np
from scipy.integrate import solve_ivp

from maglev.model import (
    CURRENT_FIT_POLE, GRAVITY, MASS, RESISTANCE, inductance_terms, mag_lev_ode,
)
from maglev.simulation import STATUS, StudyConfig


class _OutsideFit(ValueError):
    """A trial state violates the constitutive model."""


def _event(index, bound, sign):
    """Stop when the signed distance from a model or escape limit reaches zero."""
    def event(t, state):
        return sign * (state[index] - bound)

    event.terminal = True
    event.direction = -1
    return event


def _physical_rhs(t, state, voltage):
    gap, speed, current = state
    if gap > 0 and current > CURRENT_FIT_POLE:
        try:
            return mag_lev_ode(t, state, voltage)
        except ValueError as exc:
            raise _OutsideFit from exc
    # Continue the rational equations only for trial stages beyond a terminal event.
    with np.errstate(all="ignore"):
        _, D, Ls_prime, _ = inductance_terms(gap, current)
        return np.array([
            speed,
            GRAVITY + Ls_prime * current**2 / (2 * MASS),
            (voltage - RESISTANCE * current - current * Ls_prime * speed) / D,
        ])


def replay(model, control, initial_gap, config=StudyConfig(), *, strict=False):
    """Integrate one initial condition and classify the same sample times as RK4."""
    gap_limit, speed_limit, current_limit = config.escape_limits
    events = [
        _event(0, 0, 1), _event(2, CURRENT_FIT_POLE, 1),
        _event(0, gap_limit, -1), _event(1, speed_limit, -1),
        _event(1, -speed_limit, 1), _event(2, current_limit, -1),
    ]
    codes = [2, 3, 6, 6, 6, 6]
    state = model.reference.copy()
    state[0] = initial_gap
    Q, r = np.asarray(model.Q, dtype=float), float(model.R[0, 0])
    h = config.hold
    atol = np.array([1e-13, 1e-11, 1e-10]) * (.01 if strict else 1)
    window = config.horizon - config.settle_window
    cost = 0.
    recovered = True

    def result(status, time):
        return dict(
            status=STATUS.get(status, "solver_failure"), end_time_s=time,
            recovered=bool(status == 0 and recovered), cost=cost if status == 0 else None,
        )

    if not np.all(np.isfinite(state)):
        return result(5, 0)
    for event, code in zip(events, codes):
        distance = event(0, state)
        if distance < 0 or (code != 6 and distance == 0):
            return result(code, 0)
    if window <= 1e-12:
        recovered = np.all(abs(state - model.reference) <= config.tolerance[:, 0])

    for k in range(round(config.horizon / h)):
        t, stop = k * h, (k + 1) * h
        error = state - model.reference
        try:
            u = control(error)
        except (ValueError, FloatingPointError, OverflowError):
            return result(1, t)
        if not np.isfinite(u):
            return result(1, t)
        voltage = model.reference_voltage + u
        if config.voltage_limits is not None:
            voltage = np.clip(voltage, *config.voltage_limits)
            u = voltage - model.reference_voltage
        cost += h / 2 * (error @ Q @ error + r * u**2)
        if not np.isfinite(cost):
            return result(5, t)
        if u == 0 and np.all(error == 0):
            continue  # preserve the exact equilibrium

        try:
            solution = solve_ivp(
                lambda time, y: _physical_rhs(time, y, voltage), (t, stop), state,
                method="DOP853", events=events, max_step=h / 2,
                rtol=1e-12 if strict else 1e-10, atol=atol, dense_output=True,
            )
        except _OutsideFit:
            return result(4, t)
        except (ValueError, FloatingPointError, OverflowError):
            return result(-1, t)
        for times, code in zip(solution.t_events, codes):
            if times.size:
                return result(code, times[0])
        if not solution.success:
            return result(-1, solution.t[-1])

        state = solution.y[:, -1]
        if stop >= window - 1e-12:
            samples = np.linspace(t, stop, config.substeps + 1)[1:]
            errors = solution.sol(samples[samples >= window - 1e-12]) - model.reference[:, None]
            recovered &= np.all(abs(errors) <= config.tolerance)

    return result(0, config.horizon)
