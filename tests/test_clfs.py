"""Checks of the common local metric, the FL map and the Al'brekht recursion."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
import sympy as sp

from maglev.albrekht import albrekht_clf
from maglev.feedback import Feedback, feedback_terms, sontag
from maglev.feedback_linearization import feedback_linearization, sufficient_sublevel
from maglev.model import CURRENT_FIT_POLE, mag_lev_flat_reconstruction, mag_lev_model, mag_lev_ode
from maglev.numerics import compile_feedback
from maglev.riccati import linearize, solve_riccati
from maglev.taylor import TaylorJet


@pytest.fixture(scope="module")
def model():
    return mag_lev_model()


@pytest.fixture(scope="module")
def P(model):
    return solve_riccati(*linearize(model), model.Q, model.R)


@pytest.fixture(scope="module")
def fl(model, P):
    return feedback_linearization(model, P)


@pytest.fixture(scope="module")
def polynomials(model, P):
    return albrekht_clf(model, P, max_degree=6)


def test_common_riccati_hessian(model, P, fl, polynomials):
    for V in [fl.value, *polynomials.values()]:
        assert V.subs(model.origin) == 0
        assert sp.Matrix([sp.diff(V, x) for x in model.x]).subs(model.origin).is_zero_matrix
        H = sp.hessian(V, model.states).subs(model.origin)
        np.testing.assert_allclose(np.asarray(H, float), np.asarray(P, float), rtol=1e-12)


def test_total_degree_including_mixed_monomials(model, polynomials):
    assert set(polynomials) == {2, 3, 4, 5, 6}
    for degree in range(3, 7):
        correction = polynomials[degree] - polynomials[degree - 1]
        terms = sp.Poly(correction, *model.states).monoms()
        assert {sum(term) for term in terms} == {degree}
        assert any(all(term) for term in terms)


def test_stopping_at_four_gives_the_same_candidate(model, P, polynomials):
    assert albrekht_clf(model, P, max_degree=4)[4] == polynomials[4]


@pytest.mark.parametrize("Q, R", [(sp.diag(1, -1, 1), sp.eye(1)), (sp.eye(3), sp.zeros(1))])
def test_invalid_cost_weights(model, Q, R):
    with pytest.raises(ValueError):
        solve_riccati(*linearize(model), Q, R)


def test_hjb_residual_cancelled_through_degree_six(model, polynomials):
    # Independently re-expand the full HJB expression in physical coordinates.
    terms = feedback_terms(model, polynomials[6])
    jet = TaylorJet(model.states, 6)
    parts = [jet.evaluate(expr) for expr in (terms.a, -terms.d / 2, terms.q / 2)]
    for power in set().union(*parts):
        coefficients = [part.get(power, 0) for part in parts]
        scale = max(1, sum(abs(c) for c in coefficients))
        assert abs(sum(coefficients)) < 1e-10 * scale, power


@pytest.mark.parametrize("error", [[.001, .02, .3], [-.007, -.05, -.8], [.015, .1, .9]])
def test_flat_map_and_closed_loop(model, P, fl, error):
    forward = sp.lambdify(model.states, fl.phi, "numpy", cse=True)
    jacobian = sp.lambdify(model.states, fl.phi.jacobian(model.states), "numpy", cse=True)
    terms = sp.lambdify(model.states, [fl.alpha, fl.beta], "numpy", cse=True)
    z = forward(*error).reshape(3)
    physical = model.reference + error
    gap = z[0] + model.reference[0]
    state, _ = mag_lev_flat_reconstruction(gap, z[1], z[2], 0.)
    np.testing.assert_allclose(state, physical, rtol=2e-13, atol=2e-14)
    actual = mag_lev_ode(0, physical, model.reference_voltage + 1.7)
    alpha, beta = terms(*error)
    np.testing.assert_allclose(jacobian(*error) @ actual,
                               [z[1], z[2], alpha + beta * 1.7],
                               rtol=1e-12, atol=1e-10)

    direct = compile_feedback(model, Feedback(fl.direct_control))
    u = direct(error)
    velocity = mag_lev_ode(0, physical, model.reference_voltage + u)
    np.testing.assert_allclose(jacobian(*error) @ velocity, np.asarray(fl.closed_loop, float) @ z,
                               rtol=2e-12, atol=2e-9)
    _, B = linearize(model)
    K = np.asarray(model.R.LUsolve(B.T * P), float)
    inverse = np.linalg.inv(jacobian(0, 0, 0))
    weights = np.asarray(model.Q, float) + K.T @ np.asarray(model.R, float) @ K
    decrease = inverse.T @ weights @ inverse
    expected = -0.5 * z @ decrease @ z
    assert expected < 0

    terms = feedback_terms(model, fl.value)
    evaluate = sp.lambdify(model.states, [terms.V, terms.a, terms.b], "numpy", cse=True)
    V, a, b = evaluate(*error)
    assert V > 0
    np.testing.assert_allclose(a + b * u, expected, rtol=2e-11, atol=1e-9)
    assert a + b * compile_feedback(model, sontag(terms))(error) < 0


def test_nominal_sublevel_bound(model, fl):
    bounds = sufficient_sublevel(fl)
    assert 0 < bounds["rho"] < bounds["rho_upper_bound"]
    assert bounds["current_bounds_A"][0] > CURRENT_FIT_POLE
    P_z = np.asarray(fl.transformed_P, float)
    for ray in np.random.default_rng(42).normal(size=(20, 3)):
        z = np.sqrt(2 * bounds["rho"] / (ray @ P_z @ ray)) * ray
        gap = model.reference[0] + z[0]
        state, _ = mag_lev_flat_reconstruction(gap, z[1], z[2], 0.)
        assert bounds["gap_bounds_m"][0] <= gap <= bounds["gap_bounds_m"][1]
        assert bounds["current_bounds_A"][0] <= state[2] <= bounds["current_bounds_A"][1]


@pytest.mark.parametrize("initial_gap_error", [-1e-4, 1e-4])
def test_local_recovery_on_nonlinear_plant(model, P, polynomials, initial_gap_error):
    _, B = linearize(model)
    K = model.R.LUsolve(B.T * P)
    sample_times = np.linspace(0, 1, 101)
    initial = np.array([initial_gap_error, 0, 0])
    for law in (sontag(feedback_terms(model, polynomials[2])), Feedback(-(K * model.x)[0])):
        feedback = compile_feedback(model, law)

        def rhs(time, error):
            return mag_lev_ode(time, model.reference + error, model.reference_voltage + feedback(error))

        solutions = [solve_ivp(
            rhs, (0, 1), initial, method="DOP853", t_eval=sample_times,
            rtol=rtol, atol=atol, max_step=0.01,
        ) for rtol, atol in ((1e-8, 1e-10), (1e-10, 1e-12))]
        for solution in solutions:
            assert solution.success and solution.status == 0
            assert solution.t[-1] == 1
            assert np.linalg.norm(solution.y[:, -1]) < 1e-9
            assert np.all(model.reference[[0, 2], None] + solution.y[[0, 2]] > 0)
        np.testing.assert_allclose(solutions[0].y, solutions[1].y, rtol=1e-5, atol=2e-9)
