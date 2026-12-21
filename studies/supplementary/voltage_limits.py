"""Repeat the experiment with the physical coil voltage clipped to 0–10 V."""

import argparse
import hashlib

import numpy as np
from matplotlib.figure import Figure

from maglev.model import VOLTAGE_LIMITS
from maglev.results import LABELS
from maglev.simulation import StudyConfig, paper_grid
from reproduce import RESULTS, check_probes, reference, run_sweep, write_summary


def check_outcomes(data):
    """The limited-voltage reference stores a digest of every grid classification."""
    expected = reference()["cases"]["voltage_0_10"]["full_outcomes_sha256"]
    np.testing.assert_array_equal(data["initial_gap"], paper_grid())
    for name, digest in expected.items():
        outcomes = np.stack([data[f"{name}__{key}"] for key in ("status", "stable", "connected")])
        if hashlib.sha256(outcomes.astype(np.uint8).tobytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from the original 0–10 V outcomes")


def plot_limited(data, output):
    """Use LQR as the fixed cost reference for the limited-voltage case."""
    fig = Figure(figsize=(8, 6), layout="constrained")
    recovery, cost = fig.subplots(2, 1, sharex=True)
    gap = data["initial_gap"] * 1000
    for row, name in enumerate(data["names"]):
        stable = data[name + "__stable"]
        connected = data[name + "__connected"]
        color = f"C{row}"
        recovery.plot(gap[connected], np.full(connected.sum(), row), color=color, lw=3)
        islands = stable & ~connected
        recovery.plot(gap[islands], np.full(islands.sum(), row), ".", color=color, ms=2)
        paired = stable & data["LQR__stable"] & (data["LQR__cost"] > 0)
        ratio = np.full(gap.shape, np.nan)
        np.divide(data[name + "__cost"], data["LQR__cost"], out=ratio, where=paired)
        local = connected & data["LQR__connected"]
        cost.plot(gap, np.where(local, ratio, np.nan), color=color, label=LABELS[name])
        cost.plot(gap[~local], ratio[~local], ".", color=color, ms=2)
    recovery.set_yticks(range(len(LABELS)), LABELS.values())
    recovery.invert_yaxis()
    recovery.set_title("Recovery with a 0–10 V supply")
    cost.plot(12, 1, "ko", markerfacecolor="white", ms=4)
    cost.set(xlabel="Initial gap [mm]", ylabel="Cost relative to LQR", yscale="log")
    for ax in (recovery, cost):
        ax.grid(alpha=0.25)
    fig.savefig(output / "voltage_limits.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="check the five reference gaps only")
    args = parser.parse_args()
    gaps = np.array(reference()["gap_m"]) if args.quick else paper_grid()
    data = run_sweep(gaps, StudyConfig(voltage_limits=VOLTAGE_LIMITS))
    check_probes(data, case="voltage_0_10")
    if args.quick:
        print("All 40 voltage-limited probes passed.")
        return
    check_outcomes(data)
    output = RESULTS / "voltage_limits"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "simulation.npz", **data)
    write_summary(data, output)
    plot_limited(data, output)
    print(f"Verified the 0–10 V sweep and saved results in {output}")


if __name__ == "__main__":
    main()
