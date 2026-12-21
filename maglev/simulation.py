"""Simulate the physical MagLev plant under a zero-order hold.

Each state column represents one initial gap. The voltage is updated once
per hold. We check the plant domain at every RK4 stage and endpoint.
"""

from dataclasses import dataclass

import numpy as np

from .model import CURRENT_FIT_POLE, GRAVITY, MASS, RESISTANCE, inductance_terms
from .results import connected_mask


# Stored status codes agree with the publication data. A completed simulation
# can still fail the recovery test in the final 100 ms.
STATUS = {
    0: "completed", 1: "controller_failure", 2: "contact", 3: "current_branch",
    4: "inductance_domain", 5: "nonfinite", 6: "computational_escape",
}


@dataclass(frozen=True)
class StudyConfig:
    """Time in seconds, gap in metres, velocity in m/s, current in A."""

    horizon: float = 2.0
    hold: float = 0.001
    substeps: int = 2
    settle_window: float = 0.1
    position_tolerance: float = 1e-5
    velocity_tolerance: float = 1e-3
    current_tolerance: float = 1e-3
    voltage_limits: tuple | None = None
    escape_limits: tuple = (1.0, 100.0, 1000.0)

    @property
    def tolerance(self):
        return np.array([self.position_tolerance, self.velocity_tolerance,
                         self.current_tolerance])[:, None]

    def __post_init__(self):
        settings = np.r_[self.horizon, self.hold, self.settle_window, self.tolerance[:, 0]]
        if not np.all(np.isfinite(settings) & (settings > 0)):
            raise ValueError("Times and recovery tolerances must be finite and positive")
        if self.settle_window > self.horizon:
            raise ValueError("Recovery window exceeds the simulation horizon")
        if not isinstance(self.substeps, int) or self.substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if abs(round(self.horizon / self.hold) * self.hold - self.horizon) > 1e-12:
            raise ValueError("horizon must be a multiple of hold")
        if self.voltage_limits is not None:
            lower, upper = self.voltage_limits
            if not np.isfinite([lower, upper]).all() or lower >= upper:
                raise ValueError("Voltage limits must be finite and increasing")
        if (len(self.escape_limits) != 3 or not np.isfinite(self.escape_limits).all()
                or min(self.escape_limits) <= 0):
            raise ValueError("Expected three positive finite escape limits")


def paper_grid():
    """2,700 initial gaps from 0.05 to 135 mm, with the exact reference saved."""
    gaps = np.arange(1, 2701, dtype=float) * 5e-5
    gaps[np.argmin(abs(gaps - 0.012))] = 0.012
    return gaps


def plant_stage(model, x, u, limits):
    """Return the domain status and derivative of each state column.

    The physical inductance fit has a pole below the equilibrium current.
    Separate the model domain from the three administrative escape limits.
    """
    s, v, i = model.reference[:, None] + x
    max_gap, max_speed, max_current = limits
    status = np.zeros(len(s), dtype=np.int16)
    status[~np.isfinite(x).all(axis=0)] = 5
    status[(status == 0) & (s <= 0)] = 2
    status[(status == 0) & (i <= CURRENT_FIT_POLE)] = 3
    escaped = (s > max_gap) | (np.abs(v) > max_speed) | (i > max_current)
    status[(status == 0) & escaped] = 6

    # Evaluate the fit only on the equilibrium branch. Results from failed
    # columns are discarded and never enter another cost or recovery test.
    s = np.where(status == 0, s, model.reference[0])
    i = np.where(status == 0, i, model.reference[2])
    with np.errstate(all="ignore"):
        L, D, Ls_prime, Ls_second = inductance_terms(s, i)
        finite = np.isfinite([L, D, Ls_prime, Ls_second]).all(axis=0)
        status[(status == 0) & (~finite | (D <= 0) | (Ls_prime >= 0))] = 4

        acceleration = GRAVITY + Ls_prime * i**2 / (2 * MASS)
        acceleration = np.where(np.all(x == 0, axis=0), 0.0, acceleration)
        current_rate = (u - RESISTANCE * x[2] - i * Ls_prime * v) / D
        dx = np.vstack((v, acceleration, current_rate))
    status[(status == 0) & ~np.isfinite(dx).all(axis=0)] = 5
    dx[:, status != 0] = 0.0
    return status, dx


def rk4_step(rhs, x, u, t, dt):
    """One fourth-order Runge–Kutta step with constant voltage deviation u."""
    k1 = rhs(x, u, t)
    k2 = rhs(x + dt*k1/2, u, t + dt/2)
    k3 = rhs(x + dt*k2/2, u, t + dt/2)
    k4 = rhs(x + dt*k3, u, t + dt)
    return x + dt*(k1 + 2*k2 + 2*k3 + k4)/6


def simulate(model, control, gaps, config=StudyConfig(), *, trajectories=False):
    """Simulate one feedback law for initial states [s₀, 0, i*].

    Pass a compiled law and increasing gaps in metres. Only completed
    trajectories have a cost. With trajectories=True, state samples include
    both endpoints and voltage samples correspond to the intervening holds.
    """
    gaps = np.asarray(gaps, dtype=float)
    if (gaps.ndim != 1 or not gaps.size or not np.isfinite(gaps).all()
            or np.any(np.diff(gaps) <= 0)):
        raise ValueError("Expected a finite, strictly increasing vector of initial gaps")

    n = len(gaps)
    x = np.zeros((3, n))
    x[0] = gaps - model.reference[0]
    h = config.hold
    dt = h / config.substeps
    steps = round(config.horizon / h)
    window_start = config.horizon - config.settle_window
    tolerance = config.tolerance
    Q, r = np.asarray(model.Q, dtype=float), float(model.R[0, 0])
    status, _ = plant_stage(model, x, 0.0, config.escape_limits)
    failure_time = np.where(status == 0, np.nan, 0.0)
    cost = np.zeros(n)
    clipped = np.zeros(n, dtype=int)
    in_window = np.ones(n, dtype=bool)
    if window_start <= 1e-12:
        in_window &= np.all(np.abs(x) <= tolerance, axis=0)

    if trajectories:
        states = np.full((n, steps + 1, 3), np.nan)
        voltages = np.full((n, steps), np.nan)
        states[:, 0] = model.reference + x.T

    def reject(codes, time):
        """Keep the first failure of each trajectory, including intermediate stages."""
        failed = (status == 0) & (codes != 0)
        status[failed] = codes[failed]
        failure_time[failed] = time

    def rhs(state, deviation, time):
        codes, dx = plant_stage(model, state, deviation, config.escape_limits)
        reject(codes, time)
        return dx

    for k in range(steps):
        t = k * h
        if not np.any(status == 0):
            break
        x[:, status != 0] = 0.0
        u = control(x)
        reject(np.where(np.isfinite(u), 0, 1), t)
        u = np.where(status == 0, u, 0.0)

        # Saturation, if requested, applies to the actual coil voltage.
        if config.voltage_limits is not None:
            command = model.reference_voltage + u
            applied = np.clip(command, *config.voltage_limits)
            clipped += (status == 0) & (command != applied)
            u = applied - model.reference_voltage
        if trajectories:
            active = status == 0
            voltages[active, k] = model.reference_voltage + u[active]

        # Left-endpoint quadrature at the controller sampling instants.
        with np.errstate(over="ignore", invalid="ignore"):
            cost += h/2 * (np.einsum("ip,ij,jp->p", x, Q, x) + r*u**2)
        reject(np.where(np.isfinite(cost), 0, 5), t)

        for j in range(config.substeps):
            start = t + j * dt
            x = rk4_step(rhs, x, u, start, dt)
            rhs(x, u, start + dt)  # check the endpoint as well as the four stages
            x[:, status != 0] = 0.0
            if start + dt >= window_start - 1e-12:
                in_window &= np.all(np.abs(x) <= tolerance, axis=0)
        if trajectories:
            active = status == 0
            states[active, k + 1] = model.reference + x[:, active].T

    stable = (status == 0) & in_window
    cost[status != 0] = np.nan
    x[:, status != 0] = np.nan
    result = dict(status=status, stable=stable, cost=cost, failure_time=failure_time,
                  connected=connected_mask(gaps, stable, model.reference[0]),
                  saturation_steps=clipped, terminal_error=x.T)
    if trajectories:
        result.update(time=np.arange(steps + 1)*h, state=states, voltage=voltages)
    return result
