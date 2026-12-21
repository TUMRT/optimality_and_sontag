"""Physical identities and coordinate checks for the documented MagLev fit."""

import numpy as np
import pytest
import sympy as sp

from maglev.riccati import linearize
from maglev.model import (
    CURRENT_FIT_POLE,
    mag_lev_equilibrium, mag_lev_flat_reconstruction, mag_lev_model, mag_lev_ode,
)


def _inductance(s, i):
    """Independent direct transcription of the note's Table 2 fit."""
    numerator = -0.0589 + 3.71*i + 0.0162*i**2 - 0.432*i**3 + 0.0615*i**4
    denominator = -0.751 + 68*i - 1.74*i**2 - 6.84*i**3 + i**4
    gap_polynomial = 55.7 + 1.48e4*s + 4.46e4*s**2 + 3.92e7*s**3
    return numerator / denominator + 1 / gap_polynomial


@pytest.fixture(scope="module")
def model():
    return mag_lev_model()


@pytest.mark.parametrize("state,voltage", [
    ([0.012, 0.1, 2.2], 5.0),
    ([0.01, -0.03, 1.7], 3.0),
    ([0.02, 0.02, 3.2], 8.0),
])
def test_mag_lev_conserves_flux_and_matches_force_balance(state, voltage):
    """Differentiate the constitutive fit, independently of ODE derivatives."""
    s, velocity, current = state
    gap_step, current_step = 1e-7, 1e-5
    inductance_gap_derivative = (
        _inductance(s + gap_step, current) - _inductance(s - gap_step, current)
    ) / (2 * gap_step)
    flux_current_derivative = (
        (current + current_step) * _inductance(s, current + current_step)
        - (current - current_step) * _inductance(s, current - current_step)
    ) / (2 * current_step)
    derivative = mag_lev_ode(0, state, voltage)
    assert derivative.shape == (3,)
    assert derivative[0] == velocity
    np.testing.assert_allclose(
        0.0859 * derivative[1],
        0.0859 * 9.81 + inductance_gap_derivative * current**2 / 2,
        rtol=2e-8, atol=2e-10,
    )
    np.testing.assert_allclose(
        flux_current_derivative * derivative[2]
        + current * inductance_gap_derivative * velocity,
        voltage - 2.12 * current,
        rtol=2e-8, atol=2e-10,
    )


def test_mag_lev_documented_default_equilibrium(model):
    reference, voltage = mag_lev_equilibrium()
    np.testing.assert_allclose(reference, [0.012, 0, 2.2037686928658453],
                               rtol=1e-13, atol=1e-14)
    assert voltage == pytest.approx(4.671989628875592, rel=1e-13)
    np.testing.assert_allclose(mag_lev_ode(0, reference, voltage), 0, atol=1e-12)
    np.testing.assert_allclose(model.reference, reference, rtol=1e-14, atol=1e-14)
    assert model.reference_voltage == voltage
    assert model.x == sp.Matrix(model.states)
    assert tuple(map(str, model.states)) == ("e_s", "e_v", "e_i")
    assert model.Q == sp.eye(3)
    assert model.R == sp.eye(1)
    np.testing.assert_allclose(
        np.asarray(model.f.subs(dict.fromkeys(model.states, 0)), dtype=float),
        0, atol=1e-12,
    )


@pytest.mark.parametrize("gap", [0.009, 0.012, 0.016])
def test_mag_lev_symbolic_model_matches_physical_voltage_and_state_offsets(gap):
    model = mag_lev_model(reference_gap=gap)
    reference, reference_voltage = mag_lev_equilibrium(reference_gap=gap)
    np.testing.assert_allclose(model.reference, reference, atol=1e-14)
    error = np.array([0.0007, -0.04, 0.13])
    deviation_voltage = -0.23
    function = sp.lambdify(model.states, model.f + model.G * deviation_voltage,
                           modules="numpy", cse=True)
    np.testing.assert_allclose(
        np.asarray(function(*error)).reshape(3),
        mag_lev_ode(0, reference + error, reference_voltage + deviation_voltage),
        rtol=2e-12, atol=2e-12,
    )


def test_mag_lev_preserves_explicit_design_weights():
    q, r = sp.diag(100, 2, sp.Rational(1, 4)), sp.Matrix([[3]])
    model = mag_lev_model(Q=q, R=r)
    assert model.Q == q
    assert model.R == r


def test_mag_lev_linearization_matches_analytic_and_finite_difference_results(model):
    reference, voltage = mag_lev_equilibrium()
    s, _, current = reference
    c = 55.7 + 1.48e4*s + 4.46e4*s**2 + 3.92e7*s**3
    c_prime = 1.48e4 + 2*4.46e4*s + 3*3.92e7*s**2
    c_second = 2*4.46e4 + 6*3.92e7*s
    ls_prime = -c_prime / c**2
    ls_second = (2*c_prime**2 - c*c_second) / c**3
    # Published-fit differential inductance at the 12 mm equilibrium.
    differential_inductance = 0.0566804709304695
    expected_a = np.array([
        [0, 1, 0],
        [ls_second*current**2/(2*0.0859), 0, ls_prime*current/0.0859],
        [0, -current*ls_prime/differential_inductance,
         -2.12/differential_inductance],
    ])
    expected_b = np.array([[0], [0], [1/differential_inductance]])
    A, B = linearize(model)
    actual_a, actual_b = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    np.testing.assert_allclose(actual_a, expected_a, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual_b, expected_b, rtol=1e-12, atol=1e-12)

    finite_difference = np.empty((3, 3))
    for column, step in enumerate([1e-7, 1e-6, 1e-5]):
        displacement = np.eye(3)[column] * step
        finite_difference[:, column] = (
            mag_lev_ode(0, reference + displacement, voltage)
            - mag_lev_ode(0, reference - displacement, voltage)
        ) / (2*step)
    np.testing.assert_allclose(actual_a, finite_difference, rtol=2e-8, atol=2e-8)
    voltage_step = 1e-5
    finite_difference_b = (
        mag_lev_ode(0, reference, voltage + voltage_step)
        - mag_lev_ode(0, reference, voltage - voltage_step)
    ) / (2*voltage_step)
    np.testing.assert_allclose(actual_b[:, 0], finite_difference_b,
                               rtol=2e-10, atol=2e-10)
    assert np.linalg.matrix_rank(np.column_stack([
        actual_b, actual_a @ actual_b, actual_a @ actual_a @ actual_b,
    ])) == 3


@pytest.mark.parametrize("voltage", [-3.0, 14.0])
def test_mag_lev_voltage_is_not_clipped_and_accepts_size_one_inputs(voltage):
    state = [0.012, 0.03, 2.2]
    result = mag_lev_ode(0, state, voltage)
    np.testing.assert_allclose(result, mag_lev_ode(1, state, [voltage]))
    np.testing.assert_allclose(result, mag_lev_ode(1, state, [[voltage]]))
    adjacent = mag_lev_ode(0, state, voltage + 1)
    step_at_zero = mag_lev_ode(0, state, 1) - mag_lev_ode(0, state, 0)
    np.testing.assert_allclose(adjacent - result, step_at_zero, rtol=1e-13)
    assert result[2] != mag_lev_ode(0, state, np.clip(voltage, 0, 10))[2]


@pytest.mark.parametrize("state", [
    [0, 0, 2], [-0.01, 0, 2], [0.012, 0, 0], [0.012, 0, -1],
    [0.012, 0, CURRENT_FIT_POLE], [0.012, 0, CURRENT_FIT_POLE / 2],
    [np.nan, 0, 2], [0.012, np.inf, 2], [0.012, 0, np.nan],
])
def test_mag_lev_rejects_states_outside_documented_domain(state):
    with pytest.raises(ValueError):
        mag_lev_ode(0, state, 5)


@pytest.mark.parametrize("voltage", [np.nan, np.inf, -np.inf, [1, 2]])
def test_mag_lev_rejects_invalid_voltage(voltage):
    with pytest.raises(ValueError):
        mag_lev_ode(0, [0.012, 0, 2], voltage)


@pytest.mark.parametrize("gap", [0, -0.01, np.nan, np.inf])
def test_mag_lev_rejects_invalid_reference_gap(gap):
    with pytest.raises(ValueError):
        mag_lev_equilibrium(reference_gap=gap)
    with pytest.raises(ValueError):
        mag_lev_model(reference_gap=gap)


def test_mag_lev_flat_reconstruction_differentiates_to_original_ode():
    """Use one smooth output trajectory to check every reconstructed state."""
    def output(time):
        amplitude, frequency = 0.0005, 8.0
        return (
            0.012 + amplitude*np.sin(frequency*time),
            amplitude*frequency*np.cos(frequency*time),
            -amplitude*frequency**2*np.sin(frequency*time),
            -amplitude*frequency**3*np.cos(frequency*time),
        )

    time, step = 0.07, 1e-6
    y, y_dot, y_ddot, y_dddot = output(time)
    state, voltage = mag_lev_flat_reconstruction(y, y_dot, y_ddot, y_dddot)
    np.testing.assert_allclose(state[:2], [y, y_dot], rtol=0, atol=0)
    assert state[2] > 0
    derivative = mag_lev_ode(time, state, voltage)
    np.testing.assert_allclose(derivative[:2], [y_dot, y_ddot], atol=1e-12)
    before, _ = mag_lev_flat_reconstruction(*output(time - step))
    after, _ = mag_lev_flat_reconstruction(*output(time + step))
    np.testing.assert_allclose(derivative, (after - before)/(2*step),
                               rtol=2e-8, atol=2e-9)


def test_mag_lev_flat_reconstruction_of_constant_output_matches_equilibrium():
    state, voltage = mag_lev_flat_reconstruction(0.012, 0, 0, 0)
    reference, reference_voltage = mag_lev_equilibrium()
    np.testing.assert_allclose(state, reference, rtol=1e-14, atol=1e-14)
    assert voltage == pytest.approx(reference_voltage, rel=1e-14)


@pytest.mark.parametrize("jerk", [-1e4, 1e4])
def test_mag_lev_flat_reconstruction_preserves_unconstrained_voltage(jerk):
    state, voltage = mag_lev_flat_reconstruction(0.012, 0, 0, jerk)
    assert voltage < 0 or voltage > 10
    current_rate = mag_lev_ode(0, state, voltage)[2]
    s, _, current = state
    gap_step = 1e-7
    ls_prime = (_inductance(s + gap_step, current)
                - _inductance(s - gap_step, current)) / (2*gap_step)
    reconstructed_jerk = ls_prime*current*current_rate/0.0859
    assert reconstructed_jerk == pytest.approx(jerk, rel=2e-8)


@pytest.mark.parametrize("output", [
    (0.012, 0, 9.81, 0), (0.012, 0, 10, 0), (0, 0, 0, 0),
    (0.012, np.nan, 0, 0), (0.012, 0, np.inf, 0), (0.012, 0, 0, np.nan),
])
def test_mag_lev_flat_reconstruction_rejects_invalid_output_jets(output):
    with pytest.raises(ValueError):
        mag_lev_flat_reconstruction(*output)
