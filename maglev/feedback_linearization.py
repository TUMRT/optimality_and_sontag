"""Two uses of the same flat coordinates z = Φ(x) = (s − s_*, v, v̇).

The Sontag design uses a quadratic CLF pulled back to the original states.
Direct feedback linearization (FL) instead prescribes the jerk y⁽³⁾.
Both use the same local Riccati solution as the other designs.
"""

from dataclasses import dataclass

import numpy as np
import sympy as sp

from .model import EXACT_COEFFICIENTS, GRAVITY, MASS
from .riccati import linearize


@dataclass(frozen=True)
class FlatDesign:
    """CLF V, direct control and their shared change of coordinates."""

    value: sp.Expr
    direct_control: sp.Expr
    phi: sp.Matrix
    transformed_P: sp.Matrix
    closed_loop: sp.Matrix
    alpha: sp.Expr
    beta: sp.Expr
    reference_gap: float


def feedback_linearization(model, P):
    """Build the FL-CLF and the direct voltage deviation on the regular branch.

    Let T = DΦ(0). Choosing P̃ = T⁻ᵀ P T⁻¹ ensures Hess V(0) = P.
    The transformed closed-loop matrix T(A − BK)T⁻¹ ensures the same
    feedback Jacobian −K at the origin for the direct law.
    """
    gap_error, velocity, _ = model.states
    # Cancel the rational acceleration exactly before numerical evaluation.
    # This avoids subtracting two nearly equal values of g at equilibrium.
    phi = sp.Matrix([gap_error, velocity, sp.cancel(model.f[1])])
    jacobian = phi.jacobian(model.states)
    T = np.asarray(jacobian.subs(model.origin), dtype=float)
    T_inv = np.linalg.inv(T)

    # Design 3. Pull the quadratic in z back to x before taking derivatives.
    P_z = T_inv.T @ np.asarray(P, dtype=float) @ T_inv
    P_z = sp.Matrix((P_z + P_z.T) / 2)
    V = (phi.T * P_z * phi)[0] / 2

    # Design 4. In these coordinates y''' = alpha(x) + beta(x) u.
    alpha = (jacobian[2, :] * model.f)[0]
    beta = (jacobian[2, :] * model.G)[0]
    A, B = linearize(model)
    K = model.R.LUsolve(B.T * P)
    F = T @ np.asarray(A - B * K, dtype=float) @ T_inv
    # The first two rows are integrators by construction.
    F[:2] = [[0, 1, 0], [0, 0, 1]]
    F = sp.Matrix(F)
    desired_jerk = (F[2, :] * phi)[0]
    direct_control = (desired_jerk - alpha) / beta

    return FlatDesign(V, direct_control, phi, P_z, F, alpha, beta, model.reference[0])


def sufficient_sublevel(design, fraction=0.9):
    """Bound a compact invariant sublevel V ≤ ρ for nominal continuous feedback.

    On the ellipsoid zᵀP̃z ≤ 2ρ the largest absolute z_j is
    sqrt(2ρ (P̃⁻¹)_jj). Constraining the gap and acceleration keeps this
    ellipsoid inside the regular branch. This proof assumes unrestricted
    continuous feedback and does not cover the sample-and-hold simulation.
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie strictly between zero and one")

    # Use exact rationals for the stored binary64 matrices and Sylvester's
    # criterion for positive definiteness of the metric and its decrease.
    P = design.transformed_P.applyfunc(lambda value: sp.Rational(float(value)))
    F = design.closed_loop.applyfunc(lambda value: sp.Rational(float(value)))
    W = -(F.T * P + P * F)
    if any(matrix[:j, :j].det() <= 0 for matrix in (P, W) for j in (1, 2, 3)):
        raise ValueError("The chosen metric must decrease strictly under direct FL")

    gap, m, g = (sp.Rational(str(value)) for value in (design.reference_gap, MASS, GRAVITY))
    inverse = P.inv()
    rho_bound = min((gap / 2)**2 / (2 * inverse[0, 0]),
                    (g / 2)**2 / (2 * inverse[2, 2]))
    rho = sp.Rational(str(fraction)) * rho_bound

    # With |acceleration| ≤ g/2, use the monotonicity of c and c' to
    # bound the current obtained by inverting the acceleration equation.
    lower, upper = gap / 2, 3 * gap / 2
    a0, a1, a2, a3 = EXACT_COEFFICIENTS[2]

    def c(s):
        return a0 + a1*s + a2*s**2 + a3*s**3

    def c_prime(s):
        return a1 + 2*a2*s + 3*a3*s**2

    i_min_squared = m * g * c(lower)**2 / c_prime(upper)
    i_max_squared = 3 * m * g * c(upper)**2 / c_prime(lower)

    # The differential inductance is D = h(i)/b(i)² + 1/c(s).
    # Exact root counts certify h > 0 and isolate the only positive pole.
    i = sp.Symbol("current", real=True)
    n = sum(value * i**j for j, value in enumerate(EXACT_COEFFICIENTS[0]))
    b = sum(value * i**j for j, value in enumerate(EXACT_COEFFICIENTS[1]))
    h = sp.Poly((n + i * sp.diff(n, i)) * b - i * n * sp.diff(b, i), i)
    if h.count_roots(0, sp.oo) != 0 or h.eval(0) <= 0:
        raise ValueError("Could not establish positive differential inductance")
    pole_bound = sp.Rational(12, 1000)
    denominator = sp.Poly(b, i)
    if (denominator.count_roots(0, sp.oo) != 1
            or denominator.count_roots(0, pole_bound) != 1
            or i_min_squared <= pole_bound**2):
        raise ValueError("The current bound must exclude the fit pole")

    return {
        "rho": float(rho),
        "rho_upper_bound": float(rho_bound),
        "gap_bounds_m": (float(lower), float(upper)),
        "current_bounds_A": (float(sp.sqrt(i_min_squared)), float(sp.sqrt(i_max_squared))),
    }
