"""Turn the symbolic feedback laws into NumPy functions for one or many states."""

import numpy as np
import sympy as sp

from .feedback import Feedback
from .model import DesignModel, mag_lev_ode


def sontag_control(a, b, q, r, origin):
    """Compute −λ b/r stably, with one column per initial condition.

    For a < 0, rationalize the positive root to avoid near cancellation in
    a + sqrt(a² + q d). Never divide by d at b = 0. If the drift alone
    cannot decrease V there, mark that nonzero state as a controller failure.
    """
    d = b*b / r
    s = np.hypot(a, np.sqrt(q) * np.sqrt(d))
    lam = np.ones_like(a, dtype=float)
    negative = ~origin & (a < 0)
    positive = ~origin & (a >= 0) & (d > 0)
    lam[negative] = q[negative] / (s[negative] - a[negative])
    lam[positive] = (a[positive] + s[positive]) / d[positive]
    lam[~origin & (d == 0) & (a >= 0)] = np.nan
    return -b * lam / r


def compile_feedback(model: DesignModel, law: Feedback):
    """Return u(x) for a state of shape (3,) or a batch of shape (3, n).

    The simulator checks the physical domain at every integration stage.
    For a single state we check it here, and raise on an undefined controller.
    In a batch, a NaN flags just the affected trajectory.
    """
    Q = np.asarray(model.Q, dtype=float)
    r = float(model.R[0, 0])
    terms = law.terms
    if terms is None:
        direct = sp.lambdify(model.states, law.expression, "numpy", cse=True)
    else:
        evaluate = sp.lambdify(model.states, [terms.V, terms.a, terms.b], "numpy", cse=True)

    def control(x):
        x = np.asarray(x, dtype=float)
        single = x.ndim == 1
        if single:
            if x.shape != (3,):
                raise ValueError("expected three state errors")
            mag_lev_ode(0, model.reference + x, model.reference_voltage)
            x = x[:, None]
        if x.ndim != 2 or x.shape[0] != 3:
            raise ValueError("expected a state vector or columns of states")

        origin = np.all(x == 0, axis=0)
        with np.errstate(all="ignore"):
            if terms is None:
                u = np.broadcast_to(np.asarray(direct(*x), dtype=float), origin.shape)
            else:
                V, a, b = (np.broadcast_to(np.asarray(z, dtype=float), origin.shape)
                           for z in evaluate(*x))
                if law.use_sontag_multiplier:
                    q = np.einsum("ip,ij,jp->p", x, Q, x)
                    u = sontag_control(a, b, q, r, origin)
                else:
                    u = -b / r
                u = np.where(np.isfinite(V) & np.isfinite(a) & np.isfinite(b), u, np.nan)

        u = np.where(origin, 0.0, u)  # close the analytic equilibrium exactly
        if single:
            if not np.isfinite(u[0]):
                raise FloatingPointError("feedback is undefined at this state")
            return float(u[0])
        return u

    return control
