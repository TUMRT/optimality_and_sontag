"""Local CLF candidates by Al'brekht's degree-wise HJB construction.

With V₂ = xᵀPx / 2, the Riccati equation cancels the quadratic part of

    H[V] = ∇Vᵀ f − (Gᵀ∇V)ᵀ R⁻¹ (Gᵀ∇V) / 2 + xᵀQx / 2.

Each new homogeneous correction vₖ cancels the remaining degree-k terms.
Taylor polynomials enter only here. Both feedback laws use the original
rational dynamics in the physical error coordinates.
"""

import numpy as np
from scipy.linalg import solve
import sympy as sp

from .riccati import linearize
from .taylor import TaylorJet


def albrekht_clf(model, P, max_degree=6):
    """Return {2: V₂, 3: V₂ + v₃, …, N: V_N} as scalar SymPy expressions.

    Degrees refer to the total exponent, including all mixed monomials.
    This symbolic implementation is intended for the paper's low degrees.
    The separate conditioning study handles the higher-degree experiments.
    """
    if not isinstance(max_degree, int) or max_degree < 2:
        raise ValueError("max_degree must be an integer of at least two")
    x = model.x
    V = {2: sp.expand((x.T * P * x)[0] / 2)}
    if max_degree == 2:
        return V

    # Work in scaled coordinates x = S ξ so that diag(Sᵀ P S) = 1.
    xi = sp.Matrix(sp.symbols("xi_s xi_v xi_i", real=True))
    scales = 1 / np.sqrt(np.diag(np.asarray(P, dtype=float)))
    S = sp.diag(*map(float, scales))
    P_scaled = S.T * P * S
    P_scaled = (P_scaled + P_scaled.T) / 2
    f, G = _scaled_taylor_terms(model, xi, scales, max_degree)
    A, B = f[1].jacobian(xi), G[0]
    R_inv = model.R.LUsolve(sp.eye(model.R.rows))
    A_cl = A - B * R_inv * B.T * P_scaled

    # ∇vₖ has degree k − 1. Start with the gradient of the Riccati quadratic.
    gradients = {1: P_scaled * xi}
    for k in range(3, max_degree + 1):
        forcing = _residual_degree(k, gradients, f, G, R_inv)
        correction = _solve_homological_equation(xi, A_cl, forcing, k)
        gradients[k - 1] = sp.Matrix([sp.diff(correction, state) for state in xi])
        V[k] = V[k - 1] + _physical_polynomial(correction, xi, scales, x)
    return V


def _residual_degree(k, gradients, f, G, R_inv):
    """Compute just [H[V_{k−1}]]ₖ by pairing degrees that add up to k."""
    drift = sum(p.dot(f[k - i]) for i, p in gradients.items())
    # b_j is the homogeneous part of Gᵀ∇V at degree j.
    b = {}
    for i, p in gradients.items():
        for j, G_j in G.items():
            if i + j < k:
                b[i + j] = b.get(i + j, sp.zeros(G_j.cols, 1)) + G_j.T * p
    effort = sum((b[i].T * R_inv * b[k - i])[0] for i in b)
    return sp.expand(drift - effort / 2)


def _solve_homological_equation(xi, A_cl, forcing, degree):
    """Solve ∇vₖᵀ A_cl ξ = −forcing by equating monomial coefficients."""
    powers = [(i, j, degree - i - j)
              for i in range(degree + 1) for j in range(degree - i + 1)]
    index = {power: row for row, power in enumerate(powers)}
    operator = np.zeros((len(powers), len(powers)))
    A_cl = np.asarray(A_cl, dtype=float)

    # ∂ᵢ(ξ^α) times (A_cl ξ)ᵢ replaces one factor ξᵢ by ξⱼ.
    for column, alpha in enumerate(powers):
        for i, exponent in enumerate(alpha):
            if exponent:
                for j in range(len(xi)):
                    beta = list(alpha)
                    beta[i] -= 1
                    beta[j] += 1
                    operator[index[tuple(beta)], column] += exponent * A_cl[i, j]

    polynomial = sp.Poly(forcing, *xi)
    rhs = [-float(polynomial.coeff_monomial(power)) for power in powers]
    coefficients = solve(operator, rhs)
    return sp.Poly.from_dict(dict(zip(powers, coefficients)), *xi).as_expr()


def _scaled_taylor_terms(model, xi, scales, degree):
    """Split S⁻¹f(Sξ) and S⁻¹G(Sξ) into homogeneous terms.

    The drift enters multiplied by one gradient and needs degree N − 1.
    Each input term enters multiplied by two gradients and needs N − 2.
    Use the analytic linearization for the leading terms in both maps.
    """
    jet = TaylorJet(model.states, degree - 1)
    A, B = linearize(model)
    scales = np.asarray(scales, dtype=np.longdouble)

    # S⁻¹ A S and S⁻¹ B. Apply the diagonal scaling in extended precision
    # before passing the coefficients to the double-precision recursion.
    A_scaled = np.asarray(A, float) * scales[None, :] / scales[:, None]
    B_scaled = np.asarray(B, float) / scales[:, None]
    f = {1: sp.Matrix(A_scaled.astype(float)) * xi}
    G = {0: sp.Matrix(B_scaled.astype(float))}

    def homogeneous_part(vector, k):
        components = []
        for row, expression in enumerate(vector):
            terms = {
                alpha: float(value * np.prod(scales**alpha) / scales[row])
                for alpha, value in jet.evaluate(expression).items() if sum(alpha) == k
            }
            components.append(sp.Poly.from_dict(terms, *xi).as_expr())
        return sp.Matrix(components)

    for k in range(2, degree):
        f[k] = homogeneous_part(model.f, k)
        G[k - 1] = homogeneous_part(model.G, k - 1)
    return f, G


def _physical_polynomial(correction, xi, scales, x):
    """Express vₖ(ξ) in physical error coordinates by substituting ξ = S⁻¹x."""
    terms = {alpha: float(c) / float(np.prod(scales**alpha))
             for alpha, c in sp.Poly(correction, *xi).terms()}
    return sp.Poly.from_dict(terms, *x).as_expr()
