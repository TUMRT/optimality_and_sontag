"""Small checks of exploratory boundary searches and independent adaptive replay."""

import numpy as np
import pytest

from maglev.model import mag_lev_model
from maglev.results import load_archive
from maglev.simulation import StudyConfig
from studies.supplementary import validation
from studies.supplementary.solver import replay


def test_primary_brackets_stop_before_disconnected_recoveries():
    data = load_archive()
    left = validation.primary_bracket(data, "sontag_N4", "left")
    right = validation.primary_bracket(data, "sontag_N4", "right")
    np.testing.assert_allclose(left, [.00150, .00145])
    np.testing.assert_allclose(right, [.02015, .02020])


def test_refinement_starts_at_each_recovered_endpoint(monkeypatch):
    def simulate(model, control, gaps):
        stable = (gaps >= .00148) & (gaps < .02016)
        stable |= (gaps > .02017) & (gaps < .02019)  # a later recovery island
        return {"stable": stable}

    monkeypatch.setattr(validation, "simulate", simulate)
    refined = validation.refine(None, None, load_archive(), "sontag_N4", ["left", "right"])
    inside, outside = refined["left"]
    assert outside < .00148 <= inside
    inside, outside = refined["right"]
    assert inside < .02016 <= outside
    for inside, outside in refined.values():
        assert abs(inside - outside) < 5e-6


@pytest.mark.parametrize("name, direction", [("sontag_quadratic", -1), ("flatness_direct", 1)])
def test_adaptive_boundary_moves_outward_and_is_rechecked(monkeypatch, name, direction):
    endpoint = .01
    boundary = endpoint + direction * .00012

    def replay(model, control, gap, strict):
        return {"recovered": (gap - boundary) * direction < 0}

    monkeypatch.setattr(validation, "replay", replay)
    bracket = (endpoint, endpoint + direction * .000003125)
    rows = validation.adaptive(None, None, name, bracket, full=True)
    inside, outside = rows[-2:]
    assert inside["strict"] and outside["strict"]
    assert inside["recovered"] and not outside["recovered"]
    assert abs(inside["gap_mm"] - outside["gap_mm"]) <= .003126


def test_adaptive_replay_holds_and_clips_the_physical_voltage():
    model = mag_lev_model()
    config = StudyConfig(horizon=.001, settle_window=.001, voltage_limits=(0., 10.))
    calls = []

    def control(error):
        calls.append(error)
        return 12.

    row = replay(model, control, .013, config)
    assert len(calls) == 1
    assert row["status"] == "completed" and not row["recovered"]
    expected = .001 / 2 * (.001**2 + (10 - model.reference_voltage)**2)
    assert row["cost"] == pytest.approx(expected)


def test_adaptive_replay_handles_equilibrium_and_failed_runs():
    model = mag_lev_model()
    config = StudyConfig(horizon=.002, settle_window=.001)
    equilibrium = replay(model, lambda x: 0., .012, config, strict=True)
    assert equilibrium["recovered"] and equilibrium["cost"] == 0
    contact = replay(model, lambda x: 0., .0001, config)
    assert contact["status"] == "contact" and contact["cost"] is None
    assert .001 < contact["end_time_s"] < .002
    invalid = replay(model, lambda x: np.nan, .013, config)
    assert invalid["status"] == "controller_failure" and invalid["cost"] is None
