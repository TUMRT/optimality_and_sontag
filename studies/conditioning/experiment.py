"""Resumable coefficient runs and comparison in the same monomial basis."""

import hashlib
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
import sympy

from maglev import model, riccati
from . import recursion, solvers
from .recursion import Recursion, powers

REFERENCE_BITS = 160


def _version():
    digest = hashlib.sha256()
    for module in (model, riccati, recursion, solvers):
        digest.update(Path(module.__file__).read_bytes())
    for module in (np, mp, scipy, sympy):
        digest.update(module.__version__.encode())
    digest.update(str(REFERENCE_BITS).encode())
    return digest.hexdigest()[:16]


def _checkpoint(filename, reference):
    with np.load(filename, allow_pickle=False) as data:
        condition = float(data["condition"])
        coefficients = data["coefficients"]
    if reference:
        coefficients = np.array([mp.mpf(str(c)) for c in coefficients], dtype=object)
    return coefficients, condition


def degree_data(mode, last, directory):
    """Checkpoint each solved degree and rebuild its dependent series on resume."""
    state = Recursion(mode)
    path = Path(directory) / "checkpoints" / _version() / mode
    path.mkdir(parents=True, exist_ok=True)
    next_degree = 3
    for n in range(3, last + 1):
        filename = path / f"{n:03}.npz"
        if filename.exists():
            coefficients, condition = _checkpoint(filename, state.reference)
        else:
            # Rebuild the series only when there are new degrees to calculate.
            for k in range(next_degree, n):
                previous, _ = _checkpoint(path / f"{k:03}.npz", state.reference)
                state.forcing(k, replay=True)
                state.add_correction(k, previous)

            with np.errstate(over="ignore", invalid="ignore"):
                coefficients, condition = state.step(n)
            next_degree = n + 1
            stored = coefficients
            if state.reference:
                stored = np.array([mp.nstr(c, mp.mp.dps + 10) for c in coefficients])
            temporary = filename.with_suffix(".tmp.npz")
            np.savez(temporary, coefficients=stored, condition=float(condition or np.nan))
            temporary.replace(filename)
        yield coefficients, condition, state.scales


def change_basis(coefficients, scales, target, n):
    """Coefficients of v_n in y, where x=target*y and x=scales*z."""
    factors = [mp.mpf(t) / mp.mpf(s) for t, s in zip(target, scales)]
    powers_by_axis = [np.array([f**i for i in range(n+1)], dtype=object) for f in factors]
    result = coefficients.copy().astype(object)
    for exponents, table in zip(powers(n), powers_by_axis):
        result *= table[exponents]
    return result


def relative_error(coefficients, scales, reference, n):
    """Relative infinity-norm error in the reference Riccati-scaled basis."""
    expected, _, target = reference
    actual = change_basis(coefficients, scales, target, n)
    return float(max(abs(actual - expected)) / max(abs(expected)))


def results(last, reference_degree, directory, progress=print):
    """Compute each binary64 series and compare the shared prefix with 160 bits."""
    from scipy.linalg.lapack import dlamch

    def series(mode, limit):
        rows = {}
        progress(f"Running {mode} through N={limit}")
        try:
            for n, data in enumerate(degree_data(mode, limit, directory), 3):
                rows[n] = data
                if n % 10 == 0 or mode == "reference" or n == limit:
                    progress(f"  {mode} N={n}")
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            if mode == "reference":
                raise
            progress(f"  {mode} stopped at N={len(rows)+3}: {error}")
            return rows, str(error)
        return rows, ""

    with mp.workprec(REFERENCE_BITS):
        reference, _ = series("reference", reference_degree)
        for mode in ("physical", "scaled"):
            double, failure = series(mode, last)
            for n, (c, condition, scales) in double.items():
                error = relative_error(c, scales, reference[n], n) if n in reference else None
                yield dict(coordinates=mode, degree=n, monomials=len(c),
                           condition_1=condition,
                           warning=bool(1 / condition < dlamch("E")),
                           coefficient_inf=float(max(abs(c))),
                           relative_error_inf=error, failure="")
            if failure:
                n = len(double) + 3
                yield dict(coordinates=mode, degree=n, monomials=(n+1)*(n+2)//2,
                           condition_1=None, warning=None, coefficient_inf=None,
                           relative_error_inf=None, failure=failure)
