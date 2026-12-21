"""Build the eight controllers in manuscript order. Run this file for an example."""

import sympy as sp

from maglev.albrekht import albrekht_clf
from maglev.feedback import Feedback, feedback_terms, gradient, sontag
from maglev.feedback_linearization import feedback_linearization
from maglev.model import mag_lev_model
from maglev.riccati import linearize, solve_riccati


def paper_controllers():
    """Return the common error model and a dictionary of symbolic feedback laws."""
    # 1. Specify the plant and weights. x = (s − s*, v, i − i*), u = u_c − u_c*.
    model = mag_lev_model(reference_gap=0.012, Q=sp.eye(3), R=sp.eye(1))
    x = model.x
    A, B = linearize(model)
    P = solve_riccati(A, B, model.Q, model.R)
    K = model.R.LUsolve(B.T * P)

    # 2. Choose a CLF. All four candidates have the same Hessian P at x = 0.
    V2 = sp.expand((x.T * P * x)[0] / 2)
    fl = feedback_linearization(model, P)
    V_FL = fl.value
    V = albrekht_clf(model, P, max_degree=6)
    V4, V6 = V[4], V[6]  # cumulative polynomials, including mixed terms

    # 3. Evaluate the Lie derivatives using the original nonlinear f and G.
    quadratic = feedback_terms(model, V2)
    pullback = feedback_terms(model, V_FL)
    degree4 = feedback_terms(model, V4)
    degree6 = feedback_terms(model, V6)

    # 4. Choose the feedback law. Each pair shares the very same CLF derivatives.
    controllers = {
        "LQR":              Feedback(-(K * x)[0]),
        "sontag_quadratic": sontag(quadratic),
        "sontag_flatness":  sontag(pullback),
        "flatness_direct":  Feedback(fl.direct_control),
        "sontag_N4":        sontag(degree4),
        "gradient_N4":      gradient(degree4),
        "sontag_N6":        sontag(degree6),
        "gradient_N6":      gradient(degree6),
    }
    return model, controllers


if __name__ == "__main__":
    from maglev.numerics import compile_feedback
    from maglev.results import LABELS

    model, controllers = paper_controllers()
    error = [0.001, 0, 0]  # physical gap 13 mm, at rest, equilibrium current
    print("Riccati quadratic V₂(x)")
    sp.pprint(controllers["sontag_quadratic"].terms.V.evalf(6), wrap_line=False)
    print("\nCommanded coil voltage at a gap of 13 mm")
    for name, law in controllers.items():
        u = compile_feedback(model, law)
        print(f"{LABELS[name]:20s} {model.reference_voltage + u(error):10.5f} V")
