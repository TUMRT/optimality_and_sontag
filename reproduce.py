"""Reproduce the three paper panels from a fresh sweep or the publication archive."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

from maglev.results import DATA, LABELS, compare_sweep, load_archive


RESULTS = Path(__file__).resolve().parent / "results"


def run_sweep(gaps, config):
    """Synthesize the controllers and simulate one vector of gaps per controller."""
    from controllers import paper_controllers
    from maglev.numerics import compile_feedback
    from maglev.simulation import simulate

    print("Constructing the eight controllers...", flush=True)
    model, laws = paper_controllers()
    data = {"initial_gap": gaps, "names": np.array(list(laws))}
    for name, law in laws.items():
        started = perf_counter()
        control = compile_feedback(model, law)
        result = simulate(model, control, gaps, config)
        for key, values in result.items():
            data[f"{name}__{key}"] = values
        print(f"{LABELS[name]:20s} {result['stable'].sum():4d}/{len(gaps)} recovered"
              f"   {perf_counter() - started:.1f} s", flush=True)
    return data


def reference():
    return json.loads((DATA / "reference.json").read_text())


def check_probes(data, case="unlimited", *, strict=False):
    """Check five full-horizon probes, including a contact at 20.20 mm."""
    ref = reference()
    indices = np.searchsorted(data["initial_gap"], ref["gap_m"])
    np.testing.assert_array_equal(data["initial_gap"][indices], ref["gap_m"])
    np.testing.assert_array_equal(data["names"], ref["controllers"])
    for name, expected in ref["cases"][case]["probes"].items():
        status = data[name + "__status"][indices]
        for gap, actual, original in zip(ref["gap_m"], status, expected["status"]):
            if actual != original:
                print(f"{LABELS[name]} at {1000*gap:g} mm stopped with code {actual} "
                      f"(archive {original}).")
        if strict:
            np.testing.assert_array_equal(status, expected["status"], err_msg=name)
        np.testing.assert_array_equal(status == 0, np.array(expected["status"]) == 0,
                                      err_msg=name)
        np.testing.assert_array_equal(data[name + "__stable"][indices], expected["recovered"])
        np.testing.assert_array_equal(data[name + "__saturation_steps"][indices] > 0,
                                      expected["clipped"])
        np.testing.assert_allclose(data[name + "__cost"][indices],
                                   np.asarray(expected["cost"], dtype=float),
                                   rtol=1e-7, atol=1e-12, equal_nan=True, err_msg=name)


def write_summary(data, output):
    """Summarize the target-connected intervals, preserving isolated recoveries."""
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["controller", "lower_mm", "upper_mm", "connected", "disconnected"])
        for name in data["names"]:
            mask = data[name + "__connected"]
            endpoints = data["initial_gap"][mask] * 1000
            bounds = [round(endpoints[0], 5), round(endpoints[-1], 5)] if mask.any() else ["", ""]
            writer.writerow([LABELS[name], *bounds, mask.sum(),
                             (data[name + "__stable"] & ~mask).sum()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true", help="use the bundled publication data")
    mode.add_argument("--quick", action="store_true", help="check five initial gaps without plotting")
    parser.add_argument("--strict", action="store_true",
                        help="also require all stop codes and isolated outcomes to match")
    parser.add_argument("--reduced", action="store_true", help="also render panels without N=6")
    parser.add_argument("--output", type=Path, default=RESULTS, help="directory for generated files")
    args = parser.parse_args()
    if args.plot_only and args.strict:
        parser.error("--strict requires a fresh simulation")
    if args.quick and args.reduced:
        parser.error("--quick runs simulations only")

    if args.plot_only:
        data = load_archive()
        print("Using the included publication data.")
    else:
        from maglev.simulation import StudyConfig, paper_grid

        gaps = np.array(reference()["gap_m"]) if args.quick else paper_grid()
        data = run_sweep(gaps, StudyConfig())
        if args.quick:
            check_probes(data, strict=args.strict)
            print("Recovery, completion, clipping and costs agree at all 40 probes.")
            return

        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output / "simulation.npz", **data)
        compare_sweep(data, args.output / "differences.csv", strict=args.strict)

    from maglev.plotting import render

    render(data, args.output, reduced=args.reduced)
    write_summary(data, args.output)
    print(f"Saved figures and summary.csv in {args.output}")


if __name__ == "__main__":
    main()
