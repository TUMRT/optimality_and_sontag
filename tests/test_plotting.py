"""Reproduce the paper's recovery intervals and how they enter its cost panels."""

import hashlib
import json

import numpy as np
import pytest

from maglev.plotting import endpoint_indices, ratios, render
from maglev.results import DATA, LABELS, compare_sweep, connected_mask, load_archive


def test_archive_matches_independent_reference():
    data = load_archive()
    reference = json.loads((DATA / "reference.json").read_text())
    case = reference["cases"]["unlimited"]
    assert list(data["names"]) == list(LABELS) == reference["controllers"]
    probes = np.searchsorted(data["initial_gap"], reference["gap_m"])
    np.testing.assert_array_equal(data["initial_gap"][probes], reference["gap_m"])

    for name in LABELS:
        rows = [data[f"{name}__{field}"] for field in ("status", "stable", "connected")]
        outcomes = np.array(rows, dtype=np.uint8).tobytes()
        assert hashlib.sha256(outcomes).hexdigest() == case["full_outcomes_sha256"][name]
        np.testing.assert_allclose(
            data[name + "__cost"][probes],
            np.asarray(case["probes"][name]["cost"], dtype=float),
            rtol=1e-7, atol=1e-12, equal_nan=True,
        )


def test_strict_comparison_includes_costs_on_disconnected_recoveries(tmp_path):
    data = load_archive()
    path = tmp_path / "differences.csv"
    compare_sweep(data, path, strict=True)
    islands = data["sontag_N4__stable"] & ~data["sontag_N4__connected"]
    data["sontag_N4__cost"][islands] *= 1.01
    with pytest.raises(AssertionError, match="sontag_N4"):
        compare_sweep(data, path, strict=True)


def test_connected_mask_excludes_islands_and_requires_the_equilibrium():
    gaps = [.010, .011, .012, .013, .014, .015]
    recovery = [True, False, True, True, False, True]
    np.testing.assert_array_equal(
        connected_mask(gaps, recovery), [False, False, True, True, False, False]
    )
    assert not connected_mask(gaps, recovery, reference_gap=.011).any()
    assert not connected_mask(gaps, recovery, reference_gap=.020).any()
    assert connected_mask(gaps, np.ones(6, dtype=bool)).all()


def test_published_intervals_and_cost_ratios():
    data = load_archive()
    gap_mm = data["initial_gap"] * 1000
    expected = [
        (2.50, 23.70), (0.20, 38.00), (2.90, 128.75), (3.65, 78.10),
        (1.50, 20.15), (2.90, 26.05), (2.15, 24.75), (2.25, 22.60),
    ]
    for name, interval in zip(LABELS, expected):
        np.testing.assert_allclose(gap_mm[endpoint_indices(data, name)], interval)
    ratio, _, _ = ratios(data, "sontag_N6")
    assert ratio[np.argmin(abs(gap_mm - 20))] == pytest.approx(.95812744)
    assert ratio[np.argmin(abs(gap_mm - 12))] == 1


def test_gap_in_recovery_and_paired_endpoint_markers():
    data = load_archive()
    gap_mm = data["initial_gap"] * 1000
    ratio, main, islands = ratios(data, "sontag_N4")
    contact = np.argmin(abs(gap_mm - 20.20))
    assert data["sontag_N4__status"][contact] == 2
    assert data["gradient_N4__stable"][contact]
    assert np.isnan(ratio[contact])
    assert not main[contact:].any()
    assert islands[contact:].any()
    # Design 3 starts recovering at 2.90 mm, beyond design 5's lower endpoint.
    endpoints = endpoint_indices(data, "sontag_N4", ratio)
    np.testing.assert_allclose(gap_mm[endpoints], [20.15])


@pytest.mark.parametrize("reduced", [False, True])
def test_complete_pdf_sets(tmp_path, reduced):
    render(load_archive(), tmp_path, reduced=reduced)
    panels = ["recovery_slice", "cost_overview", "cost_detail"]
    suffixes = ["", "_without_n6"] if reduced else [""]
    expected = {f"maglev_{panel}{suffix}.pdf" for panel in panels for suffix in suffixes}
    assert {path.name for path in tmp_path.iterdir()} == expected
    assert all((tmp_path / name).read_bytes().startswith(b"%PDF-") for name in expected)
