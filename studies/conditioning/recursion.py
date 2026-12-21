"""Al'brekht recursion with homogeneous coefficient arrays for high degrees.

A degree-n array C represents sum C[i,j] s**i v**j I**(n-i-j) in the
chosen coordinates. Entries above i+j=n are zero. The two-dimensional
layout makes polynomial multiplication a convolution. All three variables
are deviations from equilibrium, with I denoting current deviation.
"""

from functools import lru_cache

import mpmath as mp
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import sympy as sp

from maglev.model import mag_lev_model
from maglev.riccati import linearize, solve_riccati
from .solvers import solve_double, solve_reference


def powers(n):
    """Exponents in the same order as the triangular slice C[i,j]."""
    i, j = np.triu_indices(n + 1)
    return i, j - i, n - j


def polynomial(coefficients, n):
    """Unpack the independent monomials of degree n."""
    result = np.zeros((n + 1, n + 1), dtype=coefficients.dtype)
    i, j, _ = powers(n)
    result[i, j] = coefficients
    return result


def multiply(left, right):
    """Direct convolution, avoiding FFT roundoff between disparate coefficients."""
    m, n = len(left) - 1, len(right) - 1
    product = np.zeros((m + n + 1, m + n + 1), dtype=left.dtype)
    if left.dtype == object:
        # Keep the 160-bit arithmetic and skip the unused triangular halves.
        for i in range(m + 1):
            for j in range(n + 1):
                product[i+j, :m+n-i-j+1] += np.convolve(left[i, :m-i+1], right[j, :n-j+1])
    else:
        # Each row of left acts on all rows of right by a convolution matrix.
        padded = np.pad(left, ((0, 0), (n, n)))
        matrices = sliding_window_view(padded, n + 1, axis=1)[:, :, ::-1]
        for i, matrix in enumerate(matrices):
            product[i:i+n+1] += right @ matrix.copy().T
    return product


@lru_cache(maxsize=1)
def _plant_data():
    """Split off Ax and B exactly. Only f₂, f₃ and G₃ have nonlinear terms."""
    model = mag_lev_model()
    A, B = linearize(model)
    P = solve_riccati(A, B, model.Q, model.R)
    nonlinear = (model.f[1] - (A * model.x)[1],
                 model.f[2] - (A * model.x)[2], model.G[2] - B[2])
    fractions = []
    for expression in nonlinear:
        numerator, denominator = sp.fraction(sp.together(expression))
        numerator = sp.Poly(numerator, *model.states)
        denominator = sp.Poly(denominator, *model.states)
        constant = denominator.coeff_monomial((0, 0, 0))
        # y = (numerator * input - (denominator - constant) * y) / constant
        fractions.append((
            [(alpha, c / constant) for alpha, c in numerator.terms() if sum(alpha)],
            [(alpha, -c / constant) for alpha, c in denominator.terms() if sum(alpha)],
        ))
    return A, B, P, fractions


def _reference_riccati(A, B, P):
    """Refine the stabilizing CARE solution at the reference precision (Q=I, R=1)."""
    identity = np.eye(3, dtype=object)
    for _ in range(4):
        closed = A - B @ B.T @ P
        residual = identity + A.T @ P + P @ closed
        # Newton step: closed.T @ dP + dP @ closed = -residual
        operator = np.kron(identity, closed.T) + np.kron(closed.T, identity)
        step = mp.lu_solve(mp.matrix(operator.tolist()), mp.matrix((-residual).ravel().tolist()))
        P += np.array(list(step), dtype=object).reshape(3, 3)
    return (P + P.T) / 2


def _rational_product(n, factor, inputs, outputs, dtype):
    """Compute one degree of y=(p/q)u by matching coefficients in q*y=p*u."""
    result = np.zeros((n + 1, n + 1), dtype=dtype)
    for terms, series in zip(factor, (inputs, outputs)):
        for (i, j, k), c in terms:
            degree = n - i - j - k
            if degree in series:
                size = degree + 1
                result[i:i+size, j:j+size] += series[degree] * c
    outputs[n] = result
    return result


class Recursion:
    """One independent physical, Riccati-scaled or high-precision recursion."""

    def __init__(self, mode):
        A, B, P, fractions = _plant_data()
        self.reference = mode == "reference"
        self.dtype = object if self.reference else float

        def number(x):
            return mp.mpf(str(x.evalf(mp.mp.dps + 8))) if self.reference else float(x)

        A, B, P = [np.array(matrix, dtype=self.dtype) for matrix in (A, B, P)]
        if self.reference:
            A, B, P = [np.vectorize(number, otypes=[object])(matrix) for matrix in (A, B, P)]
            P = _reference_riccati(A, B, P)

        scales = np.ones(3) if mode == "physical" else 1 / np.sqrt(P.diagonal())
        self.scales = scales
        self.closed = (A - B @ B.T @ P) * scales[None, :] / scales[:, None]
        self.input_gain = B[2, 0] / scales[2]
        self.factors = []
        for (numerator, denominator), axis in zip(fractions, (1, 2, 2)):
            def scale(alpha):
                return np.prod(scales ** np.asarray(alpha))

            self.factors.append((
                [(a, number(c) * scale(a) / scales[axis]) for a, c in numerator],
                [(a, number(c) * scale(a)) for a, c in denominator],
            ))

        # The linear gap derivative is absent from the nonlinear forcing.
        self.dv, self.di = {}, {}
        self.drift_v, self.drift_i, self.b_nonlinear, self.b = {}, {}, {}, {}
        P = scales[:, None] * P * scales[None, :]
        self.quadratic = np.array([P[r, c] / (2 if r == c else 1)
                                   for r in (2, 1, 0) for c in range(2, r-1, -1)], dtype=self.dtype)
        self.add_correction(2, self.quadratic)

    def add_correction(self, n, coefficients):
        """Store the partial derivatives needed for subsequent degrees."""
        value = polynomial(coefficients, n)
        i, j = np.indices((n, n))
        self.dv[n-1] = (j + 1) * value[:-1, 1:]
        self.di[n-1] = (n - i - j) * value[:-1, :-1]
        self.b[n-1] = self.input_gain * self.di[n-1] + self.b_nonlinear.get(n-1, 0)

    def forcing(self, n, *, replay=False):
        """Degree n of ∇V·f − b²/2, using only corrections through n−1."""
        f_v, f_i, g_i = self.factors
        drift = (_rational_product(n, f_v, self.dv, self.drift_v, self.dtype)
                 + _rational_product(n, f_i, self.di, self.drift_i, self.dtype))
        self.b[n-1] = _rational_product(n-1, g_i, self.di, self.b_nonlinear, self.dtype)

        if replay:
            return

        # Pair symmetric products in [b²/2]_n, halving the middle term.
        for k in range(1, n // 2 + 1):
            product = multiply(self.b[k], self.b[n-k])
            drift -= product / 2 if k == n-k else product
        i, j, _ = powers(n)
        return drift[i, j]

    def step(self, n):
        """Solve ∇v_n·A_c x = −[H(V_{n−1})]_n, then append v_n."""
        rhs = -self.forcing(n)
        if self.reference:
            coefficients = solve_reference(self.closed, n, rhs)
            condition = None
        else:
            coefficients, condition = solve_double(self.closed, n, rhs)
        self.add_correction(n, coefficients)
        return coefficients, condition
