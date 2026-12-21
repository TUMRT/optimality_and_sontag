"""Cross-check the high-degree solver without a full conditioning sweep."""

import csv

import mpmath as mp
import numpy as np
import sympy as sp

from maglev.albrekht import albrekht_clf
from maglev.model import mag_lev_model
from maglev.riccati import linearize, solve_riccati
from studies.conditioning import solvers
from studies.conditioning.experiment import change_basis, degree_data
from studies.conditioning.recursion import Recursion, powers
from studies.conditioning.run import main


def test_low_degrees_match_symbolic_clf():
    model = mag_lev_model()
    A, B = linearize(model)
    P = solve_riccati(A, B, model.Q, model.R)
    values = albrekht_clf(model, P, max_degree=6)
    with mp.workprec(160):
        for mode in ("physical", "scaled", "reference"):
            state = Recursion(mode)
            for n in range(3, 7):
                coefficients, _ = state.step(n)
                correction = sp.Poly(values[n] - values[n-1], *model.states)
                expected = np.array([float(correction.coeff_monomial(tuple(alpha)))
                                     for alpha in zip(*powers(n))])
                # Compare in scaled coordinates to test all mixed terms equally.
                target = change_basis(expected, np.ones(3), state.scales, n)
                np.testing.assert_allclose(np.asarray(coefficients, float), np.asarray(target, float),
                                           rtol=2e-8, atol=1e-10)


def test_reference_precision_carries_through_solver():
    def coefficients(bits):
        with mp.workprec(bits):
            state = Recursion("reference")
            for n in range(3, 7):
                c, _ = state.step(n)
            return c

    with mp.workprec(220):
        assert max(abs(coefficients(160) - coefficients(220))) < mp.mpf("1e-35")


def test_banded_solver_preserves_degree_equations(monkeypatch):
    state = Recursion("scaled")
    n = 6
    rhs = np.linspace(-1, 1, (n + 1) * (n + 2) // 2)
    dense, _ = solvers.solve_double(state.closed, n, rhs)
    monkeypatch.setattr(solvers, "DENSE_LIMIT", 4)
    band, condition = solvers.solve_double(state.closed, n, rhs)
    assert condition > 1
    np.testing.assert_allclose(dense, band, rtol=1e-10, atol=1e-13)


def test_partial_run_resumes_at_next_degree(tmp_path):
    with mp.workprec(160):
        for mode in ("reference", "physical", "scaled"):
            list(degree_data(mode, 4, tmp_path))
            resumed = list(degree_data(mode, 6, tmp_path))
            fresh = list(degree_data(mode, 6, tmp_path / "fresh"))
            for saved, new in zip(resumed, fresh):
                np.testing.assert_array_equal(saved[0], new[0])


def test_command_exports_both_coordinate_systems(tmp_path):
    main(["--max-degree", "7", "--reference-degree", "6", "--output", str(tmp_path)])
    assert (tmp_path / "conditioning.pdf").read_bytes().startswith(b"%PDF")
    with (tmp_path / "conditioning.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10
    assert {r["coordinates"] for r in rows} == {"physical", "scaled"}
    assert all(not r["relative_error_inf"] for r in rows if r["degree"] == "7")
    assert [(r["coordinates"], r["degree"]) for r in rows if r["warning"] == "True"] == [
        ("physical", "6"), ("physical", "7")]


def test_archived_plot_handles_near_overflow_coefficients(tmp_path, capsys):
    main(["--plot-only", "--output", str(tmp_path)])
    assert (tmp_path / "reference.pdf").read_bytes().startswith(b"%PDF")
    output = capsys.readouterr().out
    assert "first warning 6 | first error > 1% 41 | finite through 111" in output
    assert "first warning 38 | first error > 1% 52 | finite through 200" in output
