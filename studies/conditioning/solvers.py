"""Linear solvers for the degree-n action of ∇v_n · A_c x."""

import numpy as np
from scipy.linalg.lapack import dgbtrf, dgbtrs, dgecon, dgetrf, dgetrs
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import LinearOperator, onenormest


DENSE_LIMIT = 56


def entries(A, n):
    """Each x_j ∂/∂x_i shifts exactly one exponent, with weight α_i A_ij."""
    i, j = np.triu_indices(n + 1)
    powers = np.stack((i, j - i, n - j))
    for k in range(3):
        columns = np.flatnonzero(powers[k])
        for ell in range(3):
            if A[k, ell] == 0:
                continue
            shifted = powers[:, columns].copy()
            shifted[k] -= 1
            shifted[ell] += 1
            a, b, _ = shifted
            # The first a rows of the triangular coefficient array have
            # (n+1) + n + ... + (n+2-a) entries.
            rows = a * (2*n + 3 - a) // 2 + b
            yield rows, columns, powers[k, columns] * A[k, ell]


def solve_double(A, n, rhs):
    """Return a binary64 solution and a 1-norm condition estimate."""
    if not np.all(np.isfinite(rhs)):
        raise FloatingPointError("nonfinite forcing")
    rows, cols, values = (np.concatenate(block) for block in zip(*entries(A, n)))
    operator = csc_matrix((values, (rows, cols)), shape=(len(rhs), len(rhs)))
    norm = float(abs(operator).sum(axis=0).max())
    if n <= DENSE_LIMIT:
        lu, piv, info = dgetrf(operator.toarray(order="F"), overwrite_a=True)
        if info:
            raise np.linalg.LinAlgError(f"LU factorization failed ({info})")
        reciprocal, info = dgecon(lu, norm)
        if info:
            raise np.linalg.LinAlgError(f"condition estimation failed ({info})")
        condition = 1 / reciprocal if reciprocal else np.inf
        solution, info = dgetrs(lu, piv, rhs)
        if info:
            raise np.linalg.LinAlgError(f"linear solve failed ({info})")
    else:
        # At n=200 the dense matrix would have 20,301² entries.
        solve = _factor_banded(operator, n)
        inverse = LinearOperator(operator.shape, matvec=solve,
                                 rmatvec=lambda b: solve(b, transpose=True), dtype=float)
        solution = solve(rhs)
        condition = norm * onenormest(inverse, t=1)
    if not np.isfinite(solution).all():
        raise FloatingPointError("nonfinite coefficients")
    return solution, condition


def _factor_banded(operator, n):
    """Retain LAPACK partial pivoting using only the nonzero diagonals."""
    width = n + 1
    matrix = operator.tocoo()
    band = np.zeros((3 * width + 1, matrix.shape[1]), order="F")
    band[2 * width + matrix.row - matrix.col, matrix.col] = matrix.data
    lu, piv, info = dgbtrf(band, width, width, overwrite_ab=True)
    if info:
        raise np.linalg.LinAlgError(f"Banded LU factorization failed ({info})")

    def solve(rhs, transpose=False):
        result, info = dgbtrs(lu, width, width, rhs.reshape(-1, 1), piv, trans=int(transpose))
        if info:
            raise np.linalg.LinAlgError(f"Banded solve failed ({info})")
        return result.reshape(rhs.shape)

    return solve


def solve_reference(A, n, rhs):
    """Partial-pivoting elimination in the active band, using mp.mpf throughout."""
    size = len(rhs)
    operator = np.zeros((size, size), dtype=object)
    width = n + 1
    for rows, cols, values in entries(A, n):
        operator[rows, cols] += values
    for k in range(size):
        below = slice(k + 1, k + width + 1)
        # Row pivoting can widen the upper band by at most another width.
        right = slice(k + 1, k + 2 * width + 1)
        pivot = k + np.argmax(abs(operator[k:k+width+1, k]))
        if pivot != k:
            operator[[k, pivot], k:k+2*width+1] = operator[[pivot, k], k:k+2*width+1]
            rhs[[k, pivot]] = rhs[[pivot, k]]
        factors = operator[below, k] / operator[k, k]
        operator[below, right] -= np.outer(factors, operator[k, right])
        rhs[below] -= factors * rhs[k]
    for k in reversed(range(size)):
        right = slice(k + 1, k + 2 * width + 1)
        rhs[k] = (rhs[k] - (operator[k, right] * rhs[right]).sum()) / operator[k, k]
    return rhs
