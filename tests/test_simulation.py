"""Check the physical plant, held-input protocol, guards and archive comparison."""

import numpy as np
import pytest

from maglev.model import CURRENT_FIT_POLE, mag_lev_model, mag_lev_ode
from maglev.results import compare_sweep, load_archive
from maglev.simulation import StudyConfig, paper_grid, plant_stage, simulate


@pytest.fixture(scope="module")
def model():
    return mag_lev_model()


def test_batched_plant_matches_physical_ode(model):
    x = np.array([[0., .0007, -.001], [0., -.02, .03], [0., .12, -.2]])
    u = np.array([0., -.7, 1.2])
    status, actual = plant_stage(model, x, u, StudyConfig().escape_limits)
    expected = np.column_stack([
        mag_lev_ode(0., model.reference + state, model.reference_voltage + voltage)
        for state, voltage in zip(x.T, u)
    ])
    assert not status.any()
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


def test_regular_branch_and_administrative_limits(model):
    physical = np.array([
        model.reference, [0., 0., 150.], [.012, 0., CURRENT_FIT_POLE * .99],
        [.012, np.nan, 2.], [1.1, 0., 2.], [.012, 150., 2.], [.012, 0., 1001.],
    ])
    errors = physical.T - model.reference[:, None]
    status, _ = plant_stage(model, errors, 0., StudyConfig().escape_limits)
    np.testing.assert_array_equal(status, [0, 2, 3, 5, 6, 6, 6])
    relaxed, _ = plant_stage(model, errors, 0., (2., 200., 2000.))
    np.testing.assert_array_equal(relaxed, [0, 2, 3, 5, 0, 0, 0])


def test_constitutive_guard(model, monkeypatch):
    def invalid_terms(s, i):
        return np.ones(2), np.array([0., 1.]), np.array([-1., 0.]), np.ones(2)
    monkeypatch.setattr("maglev.simulation.inductance_terms", invalid_terms)
    status, _ = plant_stage(model, np.zeros((3, 2)), 0., StudyConfig().escape_limits)
    np.testing.assert_array_equal(status, [4, 4])


@pytest.mark.parametrize("options", [
    {"escape_limits": (1., 100.)}, {"escape_limits": (1., 2., np.inf)},
    {"escape_limits": (1., -1., 1.)}, {"hold": .003}, {"substeps": 0},
    {"settle_window": 3.}, {"voltage_limits": (1., 0.)},
])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        StudyConfig(**options)


@pytest.mark.parametrize("limits", [None, (0., 10.)])
@pytest.mark.parametrize("deviation", [-8., 13.])
def test_held_voltage_and_cost_against_physical_ode(model, limits, deviation):
    config = StudyConfig(horizon=.001, settle_window=.001, voltage_limits=limits)
    calls = []

    def control(x):
        calls.append(x.copy())
        return np.full(x.shape[1], deviation)

    gap = .020
    result = simulate(model, control, [gap], config, trajectories=True)
    assert len(calls) == 1
    voltage = model.reference_voltage + deviation
    if limits:
        voltage = np.clip(voltage, *limits)
    assert result["voltage"][0, 0] == voltage
    assert result["saturation_steps"][0] == int(limits is not None)
    expected_cost = .001 / 2 * ((gap - .012)**2 + (voltage - model.reference_voltage)**2)
    np.testing.assert_allclose(result["cost"], [expected_cost], rtol=1e-13)
    physical = model.reference.copy()
    physical[0] = gap
    dt = .0005
    for _ in range(2):
        k1 = mag_lev_ode(0, physical, voltage)
        k2 = mag_lev_ode(0, physical + dt*k1/2, voltage)
        k3 = mag_lev_ode(0, physical + dt*k2/2, voltage)
        k4 = mag_lev_ode(0, physical + dt*k3, voltage)
        physical += dt*(k1 + 2*k2 + 2*k3 + k4)/6
    np.testing.assert_allclose(result["state"][0, -1], physical, rtol=1e-11, atol=1e-13)


def test_failure_does_not_affect_other_trajectories(model):
    config = StudyConfig(horizon=.005, settle_window=.002)
    data = simulate(model, lambda x: np.where(x[0] > 0, np.nan, 0.),
                    [0., .00005, .012, .013], config)
    np.testing.assert_array_equal(data["status"], [2, 2, 0, 1])
    assert 0 < data["failure_time"][1] < config.horizon
    np.testing.assert_array_equal(data["stable"], [False, False, True, False])
    np.testing.assert_array_equal(data["cost"], [np.nan, np.nan, 0., np.nan])


def test_settling_window_includes_its_first_endpoint(model, monkeypatch):
    def decay(model, x, u, limits):
        return np.zeros(x.shape[1], dtype=int), -1e4*x
    monkeypatch.setattr("maglev.simulation.plant_stage", decay)
    config = StudyConfig(horizon=.0001, hold=.0001, substeps=1, settle_window=.0001)
    result = simulate(model, lambda x: np.zeros(x.shape[1]), [.01202], config)
    assert abs(result["terminal_error"][0, 0]) < config.position_tolerance
    assert not result["stable"][0]


def test_fresh_comparison_reports_disconnected_changes_and_checks_main_curve(tmp_path):
    data = load_archive()
    np.testing.assert_array_equal(paper_grid(), data["initial_gap"])
    path = tmp_path / "differences.csv"
    data["LQR__status"][-1] = 1
    compare_sweep(data, path)
    assert "LQR,135.0,status" in path.read_text()
    data["LQR__cost"][300] *= 2
    with pytest.raises(AssertionError, match="Connected"):
        compare_sweep(data, path)
