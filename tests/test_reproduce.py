"""The reader's entry points and the distinction between fresh and archived data."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from maglev.results import load_archive
from reproduce import check_probes, reference


def test_plot_only_from_another_directory(tmp_path):
    script = Path(__file__).resolve().parents[1] / "reproduce.py"
    subprocess.run([sys.executable, str(script), "--plot-only", "--output", "panels"],
                   cwd=tmp_path, check=True)
    output = tmp_path / "panels"
    assert len(list(output.glob("*.pdf"))) == 3
    assert not (output / "simulation.npz").exists()
    with (output / "summary.csv").open(newline="") as file:
        summary = list(csv.DictReader(file))
    assert len(summary) == 8
    assert summary[2]["controller"] == "Sontag-FL-CLF"
    assert float(summary[2]["upper_mm"]) == 128.75


def test_quick_check_reports_changed_failure_codes(capsys):
    data = load_archive()
    for name in data["names"]:
        data[name + "__saturation_steps"] = np.zeros(len(data["initial_gap"]), dtype=int)
    check_probes(data, strict=True)
    index = np.searchsorted(data["initial_gap"], reference()["gap_m"][-1])
    data["sontag_quadratic__status"][index] = 3
    check_probes(data)
    assert "40 mm" in capsys.readouterr().out
    with pytest.raises(AssertionError):
        check_probes(data, strict=True)
    data["sontag_quadratic__stable"][index] = True
    with pytest.raises(AssertionError):
        check_probes(data)
