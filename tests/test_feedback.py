"""Check the symbolic laws and the separately stabilized numerical evaluation."""

import numpy as np
import pytest
import sympy as sp

from controllers import paper_controllers
from maglev.feedback import feedback_terms, gradient, sontag
from maglev.model import mag_lev_model
from maglev.numerics import compile_feedback, sontag_control
from maglev.results import LABELS


@pytest.fixture(scope="module")
def design():
    model, laws = paper_controllers()
    return model, laws, {name: compile_feedback(model, law) for name, law in laws.items()}


def test_paper_order_and_common_clfs(design):
    model, laws, _ = design
    assert list(laws) == list(LABELS)
    for degree in (4, 6):
        pair = laws[f"sontag_N{degree}"], laws[f"gradient_N{degree}"]
        assert pair[0].terms is pair[1].terms
        terms = pair[0].terms
        assert terms.b == model.G[2] * sp.diff(terms.V, model.x[2])
        assert pair[1].expression == -terms.w


@pytest.mark.parametrize("name", LABELS)
def test_symbolic_scalar_and_batch_agree(design, name):
    model, laws, controls = design
    x = np.array([[.001, -.003, .005], [0., -.02, .03], [0., .12, -.2]])
    evaluate = sp.lambdify(model.states, laws[name].expression, "math", cse=True)
    expected = [evaluate(*state) for state in x.T]
    control = controls[name]
    np.testing.assert_allclose(control(x), expected, rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose([control(state) for state in x.T], expected, rtol=2e-10, atol=2e-10)
    assert control(np.zeros(3)) == 0.
    with pytest.raises(ValueError):
        control([-model.reference[0], 0., 0.])


@pytest.mark.parametrize("name", list(LABELS)[1:])
def test_shared_lqr_jacobian(design, name):
    _, _, controls = design
    directions = np.vstack((np.eye(3), -np.eye(3), [[1, 2, 3], [-2, 1, 3]]))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    discrepancies = []
    for radius in (1e-6, 1e-7):
        x = radius * directions.T
        difference = controls[name](x) - controls["LQR"](x)
        discrepancies.append(np.max(abs(difference)) / radius)
    # First-order agreement gives a quadratic difference in the control signal.
    assert discrepancies[1] / discrepancies[0] == pytest.approx(0.1, rel=.04)


def test_weighted_laws_accept_a_user_supplied_expression():
    model = mag_lev_model(Q=sp.diag(2, 3, 5), R=sp.Matrix([[7]]))
    x = model.x
    V = x.dot(x)/2 + 3*x[0]**4
    terms = feedback_terms(model, V)
    for law in (gradient(terms), sontag(terms)):
        error = [.002, .01, .1]
        symbolic = float(law.expression.subs(dict(zip(x, error))))
        actual = compile_feedback(model, law)(error)
        assert actual == pytest.approx(symbolic, rel=1e-10)


def test_b_zero_condition_is_specific_to_sontag():
    model = mag_lev_model()
    # Here b = 0 identically and a = gap error times velocity.
    terms = feedback_terms(model, model.x[0]**2 / 2)
    assert compile_feedback(model, gradient(terms))([.001, .2, 0]) == 0
    control = compile_feedback(model, sontag(terms))
    assert control([.001, -.2, 0]) == 0
    with pytest.raises(FloatingPointError):
        control([.001, .2, 0])


def test_rationalized_branch_avoids_cancellation():
    u = sontag_control(np.array([-1e16]), np.ones(1), np.ones(1), 1., np.array([False]))
    np.testing.assert_allclose(u, [-5e-17], atol=0, rtol=1e-14)
