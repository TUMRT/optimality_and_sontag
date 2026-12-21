"""Check how sensitive the sampled recovery boundaries are to numerical settings.

Run `python -m studies.supplementary.validation` for the upper Direct FL
boundary. Add `--full` for both ends of all eight controllers and the three
focused sensitivity studies. Add `--adaptive` for independent DOP853 replays.
These exploratory results stay separate from the primary paper grid.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from controllers import paper_controllers
from maglev.numerics import compile_feedback
from maglev.results import LABELS, load_archive
from maglev.simulation import STATUS, StudyConfig, simulate
from .solver import replay


OUTPUT = Path(__file__).resolve().parents[2] / "results" / "validation"
FOCUS = {"sontag_quadratic": "left", "sontag_flatness": "right", "flatness_direct": "right"}
SPACING = 5e-5  # 50 µm between primary samples
DIVISIONS = 16  # 3.125 µm per refined interval


def mm(gap):
    """Convert to millimetres for display, keeping the full grid resolution."""
    return round(gap * 1000, 6)


def primary_bracket(data, name, side):
    """Return a recovered endpoint and the first failed neighbour, in that order."""
    indices = np.flatnonzero(data[name + "__connected"])
    gap = data["initial_gap"]
    if not indices.size:
        raise ValueError(f"{name} has no recovery interval containing the equilibrium")
    inside = indices[0] if side == "left" else indices[-1]
    outside = inside + (-1 if side == "left" else 1)
    if not 0 <= outside < gap.size or data[name + "__stable"][outside]:
        raise ValueError(f"No adjacent failure on the {side} of {name}")
    return gap[inside], gap[outside]


def refine(model, control, data, name, sides):
    """Probe each primary bracket in one batch, walking outwards from recovery.

    The first failed test delimits the refined interval even if the controller
    recovers again at a more distant gap. The fine grid also covers every
    midpoint of the four bisections needed to reach a width below 5 µm.
    """
    scans = {}
    for side in sides:
        inside, outside = primary_bracket(data, name, side)
        scans[side] = np.linspace(inside, outside, DIVISIONS + 1)
    gaps = np.unique(list(scans.values()))
    result = simulate(model, control, gaps)
    brackets = {}
    for side, scan in scans.items():
        indices = np.searchsorted(gaps, scan)
        failures = np.flatnonzero(~result["stable"][indices])
        if not failures.size or failures[0] == 0 or result["stable"][indices[-1]]:
            raise ValueError(f"{name} {side} did not reproduce the archived endpoints")
        first = failures[0]
        success, failure = scan[first - 1], scan[first]
        brackets[side] = (success, failure)
        print(f"  {side}  recovered {mm(success):.6f} mm, failed {mm(failure):.6f} mm",
              flush=True)
    return brackets


def sensitivity(model, control, name, gaps, full):
    """Vary the RK4 step, horizon and hold independently on the same initial gaps."""
    base = StudyConfig()
    settings = [base, replace(base, substeps=4)]
    if full:
        settings.extend([
            replace(base, substeps=8),
            replace(base, substeps=8, horizon=4.),
            replace(base, substeps=4, hold=.0005),
        ])
    for config in settings:
        print(f"  {config.substeps} RK4 steps per {config.hold * 1000:g} ms hold, "
              f"horizon {config.horizon:g} s", flush=True)
        result = simulate(model, control, gaps, config)
        for j, gap in enumerate(gaps):
            yield dict(
                controller=name, gap_mm=mm(gap), substeps=config.substeps,
                hold_ms=config.hold * 1000, horizon_s=config.horizon,
                status=STATUS[result["status"][j]], recovered=result["stable"][j],
                cost=result["cost"][j] if result["status"][j] == 0 else None,
            )


def adaptive(model, control, name, bracket, full):
    """Replay the RK4 endpoints. In full mode also locate the DOP853 boundary."""
    rows = []

    def probe(gap, phase, strict=False):
        row = replay(model, control, gap, strict=strict)
        rows.append(dict(controller=name, gap_mm=mm(gap), phase=phase, strict=strict, **row))
        outcome = "recovered" if row["recovered"] else "failed"
        print(f"  {phase}  {mm(gap):.6f} mm  {outcome}", flush=True)
        return row["recovered"]

    inside, outside = bracket
    recovered = probe(inside, "RK4 endpoints")
    extends = probe(outside, "RK4 endpoints")
    if not full:
        return rows
    if not recovered:
        raise ValueError(f"{name} lost the inner RK4 endpoint during adaptive replay")

    # If both endpoints recover, walk outwards in steps of 50 µm until the
    # first observed failure. Bisect this new bracket to the same resolution.
    direction = -1 if FOCUS[name] == "left" else 1
    for _ in range(50):
        if not extends:
            break
        inside, outside = outside, outside + direction * SPACING
        if outside <= 0:
            raise ValueError(f"{name} reached the lower model boundary")
        extends = probe(outside, "outward search")
    if extends:
        raise ValueError(f"{name} found no failure within 50 outward steps")

    while abs(inside - outside) > SPACING / DIVISIONS + 1e-14:
        midpoint = (inside + outside) / 2
        if probe(midpoint, "bisection"):
            inside = midpoint
        else:
            outside = midpoint
    for gap in (inside, outside):
        probe(gap, "DOP853 endpoints", strict=True)
    return rows


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(output=OUTPUT, *, full=False, use_adaptive=False):
    """Use the archived intervals as starting points and simulate all new probes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = load_archive()
    model, laws = paper_controllers()
    names = list(LABELS) if full else ["flatness_direct"]
    controls = {name: compile_feedback(model, laws[name]) for name in names}
    brackets, rows = {}, []
    for name in names:
        print(f"Refining {LABELS[name]}", flush=True)
        sides = ("left", "right") if full else ("right",)
        brackets[name] = refine(model, controls[name], data, name, sides)
        for side, (success, failure) in brackets[name].items():
            inside, outside = primary_bracket(data, name, side)
            rows.append(dict(
                controller=name, side=side,
                primary_recovered_mm=mm(inside), primary_failed_mm=mm(outside),
                refined_recovered_mm=mm(success), refined_failed_mm=mm(failure),
                width_um=round(abs(failure - success) * 1e6, 3),
            ))
    save(output / "brackets.csv", rows)

    # All focused controllers see the same probes, including a 50 µm neighbour
    # either side of each refined bracket and a few representative larger gaps.
    focused = [name for name in names if name in FOCUS]
    probes = [.012, .04, .06, .10, .12] if full else []
    for name in focused:
        for pair in brackets[name].values():
            probes.extend([*pair, min(pair) - SPACING, max(pair) + SPACING])
    gaps = np.unique(probes)
    rows = []
    for name in focused:
        print(f"Testing sensitivity of {LABELS[name]}", flush=True)
        rows.extend(sensitivity(model, controls[name], name, gaps, full))
    save(output / "sensitivity.csv", rows)

    if use_adaptive:
        rows = []
        for name in focused:
            print(f"Replaying {LABELS[name]} with DOP853", flush=True)
            pair = brackets[name][FOCUS[name]]
            rows.extend(adaptive(model, controls[name], name, pair, full))
        save(output / "adaptive.csv", rows)
    print(f"Validation tables saved in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="check all eight controllers")
    parser.add_argument("--adaptive", action="store_true", help="include DOP853 replays")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output, full=args.full, use_adaptive=args.adaptive)


if __name__ == "__main__":
    main()
