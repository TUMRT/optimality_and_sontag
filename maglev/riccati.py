"""Common linearization and local LQR value V₂(x) = xᵀ P x / 2."""

import numpy as np
from scipy.linalg import solve_continuous_are
import sympy as sp


def linearize(model):
    """Return A = Df(0) and B = G(0) in equilibrium-error coordinates."""
    if model.f.subs(model.origin) != sp.zeros(len(model.states), 1):
        raise ValueError("Shift the plant to an equilibrium with f(0) = 0")
    A = model.f.jacobian(model.states).subs(model.origin)
    B = model.G.subs(model.origin)
    return A, B


def solve_riccati(A, B, Q, R):
    """Solve AᵀP + PA − PBR⁻¹BᵀP + Q = 0 and return P as a SymPy matrix.

    The paper uses positive definite Q and R. A semidefinite Q is also
    admissible if the resulting P is positive definite and stabilizing.
    """
    A, B, Q, R = (np.asarray(matrix, dtype=float) for matrix in (A, B, Q, R))
    if not np.allclose(Q, Q.T) or not np.allclose(R, R.T):
        raise ValueError("Q and R must be symmetric")
    if np.linalg.eigvalsh(Q).min() < 0 or np.linalg.eigvalsh(R).min() <= 0:
        raise ValueError("Q must be positive semidefinite and R positive definite")

    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    if np.linalg.eigvalsh(P).min() <= 0 or np.linalg.eigvals(A - B @ K).real.max() >= 0:
        raise ValueError("The Riccati solution must be positive definite and stabilizing")

    residual = A.T @ P + P @ A - P @ B @ K + Q
    scale = max(1.0, np.linalg.norm(A.T @ P, np.inf), np.linalg.norm(Q, np.inf))
    if np.linalg.norm(residual, np.inf) > 1e-8 * scale:
        raise ValueError("Large Riccati residual")
    return sp.Matrix(P)
