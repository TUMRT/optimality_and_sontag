"""Steps 3 and 4 of the design algorithm for the single-input MagLev system."""

from dataclasses import dataclass

import sympy as sp

from .model import DesignModel


@dataclass(frozen=True)
class Terms:
    """Scalar expressions for one CLF candidate and the original nonlinear plant."""

    V: sp.Expr
    a: sp.Expr       # L_f V
    b: sp.Expr       # L_G V
    q: sp.Expr       # xᵀ Q x
    w: sp.Expr       # R⁻¹ b
    d: sp.Expr       # bᵀ R⁻¹ b


def feedback_terms(model: DesignModel, V: sp.Expr) -> Terms:
    """Differentiate any scalar V(x) in the model's error coordinates."""
    x = model.x
    V = sp.sympify(V)
    if not isinstance(V, sp.Expr) or V.free_symbols - set(x):
        raise ValueError("V must be a scalar expression in the model states")

    grad_V = sp.Matrix([sp.diff(V, xi) for xi in x])
    a = grad_V.dot(model.f)
    b = grad_V.dot(model.G)
    q = x.dot(model.Q * x)
    w = b / model.R[0, 0]
    d = b * w
    return Terms(V, a, b, q, w, d)


@dataclass(frozen=True)
class Feedback:
    """Symbolic voltage deviation u(x), with its ingredients for numerical use."""

    expression: sp.Expr
    terms: Terms | None = None
    use_sontag_multiplier: bool = False


def gradient(terms: Terms) -> Feedback:
    """Use the HJB feedback with multiplier λ = 1."""
    return Feedback(-terms.w, terms)


def sontag(terms: Terms) -> Feedback:
    """Use the positive root of d λ² − 2a λ − q = 0 wherever b is nonzero."""
    a, q, d = terms.a, terms.q, terms.d
    multiplier = (a + sp.sqrt(a**2 + q*d)) / d
    u = sp.Piecewise(
        (-terms.w * multiplier, sp.Ne(terms.b, 0)),
        (0, True),
    )
    return Feedback(u, terms, use_sontag_multiplier=True)
