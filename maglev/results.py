"""Shared numerical results and identifiers for the paper's eight controllers."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data"
LABELS = {
    "LQR": "LQR",
    "sontag_quadratic": "Quadratic Sontag",
    "sontag_flatness": "Sontag-FL-CLF",
    "flatness_direct": "Direct FL",
    "sontag_N4": "Sontag N=4",
    "gradient_N4": "Gradient N=4",
    "sontag_N6": "Sontag N=6",
    "gradient_N6": "Gradient N=6",
}


def load_archive():
    """Read the checksummed publication data independently of the working directory."""
    metadata = json.loads((DATA / "paper_results.json").read_text())
    path = DATA / metadata["data_file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["data_sha256"]:
        raise ValueError(f"{path} differs from the original publication archive")
    # The original archive called the Gradient controllers hjb_N4 and hjb_N6.
    with np.load(path, allow_pickle=False) as archive:
        data = {key.replace("hjb_", "gradient_"): archive[key] for key in archive.files}
    data["names"] = np.array([name.replace("hjb_", "gradient_") for name in data["names"]])
    return data


def connected_mask(gap, stable, reference_gap=.012):
    """Mark the run of recovered gaps containing the target on a sorted grid.

    With no recovered target sample, all entries are False. This keeps small
    probe runs usable even when the initial conditions omit the equilibrium.
    """
    gap = np.asarray(gap)
    stable = np.asarray(stable, dtype=bool)
    if gap.ndim != 1 or stable.shape != gap.shape or not np.all(np.diff(gap) > 0):
        raise ValueError("Expected increasing gaps and a matching recovery mask")
    target = np.flatnonzero(np.isclose(gap, reference_gap, rtol=0, atol=1e-14))
    connected = np.zeros_like(stable)
    if not target.size or not stable[target[0]]:
        return connected

    # The nearest failures on either side delimit the run of recoveries.
    failures = np.flatnonzero(~stable)
    first = failures[failures < target[0]].max(initial=-1) + 1
    stop = failures[failures > target[0]].min(initial=gap.size)
    connected[first:stop] = True
    return connected


def compare_sweep(data, path, *, strict=False):
    """Report every discrepancy and verify all equilibrium-connected samples.

    Isolated recoveries and the first stop on failed trajectories can change
    with roundoff. Record these too, without replacing any simulated sample.
    """
    archive = load_archive()
    np.testing.assert_array_equal(data["initial_gap"], archive["initial_gap"])
    np.testing.assert_array_equal(data["names"], archive["names"])
    rows = []
    for name in data["names"]:
        connected = archive[name + "__connected"]
        for field in ("connected", "stable", "status", "cost"):
            key = name + "__" + field
            actual, expected = data[key], archive[key]
            if field == "cost":
                equal = np.isclose(actual, expected, rtol=1e-7, atol=1e-12, equal_nan=True)
            else:
                equal = actual == expected
            for i in np.flatnonzero(~equal):
                rows.append([name, round(1000 * data["initial_gap"][i], 5), field,
                             expected[i], actual[i], bool(connected[i])])

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["controller", "gap_mm", "field", "archived", "simulated",
                         "in_archived_connected_interval"])
        writer.writerows(rows)

    if any(field == "connected" or inside for _, _, field, _, _, inside in rows):
        raise AssertionError(f"Connected recovery or its costs differ. See {path}")
    if strict and rows:
        raise AssertionError(f"Strict comparison failed for {rows[0][0]}. See {path}")
    if rows:
        counts = {field: sum(row[2] == field for row in rows)
                  for field in ("stable", "status", "cost")}
        print("All connected intervals and their costs agree with the publication data.")
        print(f"Outside those intervals, {counts['stable']} recovery flags, "
              f"{counts['status']} stop codes and {counts['cost']} costs differ. See {path}.")
        print("Use --plot-only to draw the exact archived samples.")
    else:
        print("All 21,600 outcomes and costs agree with the publication data.")
