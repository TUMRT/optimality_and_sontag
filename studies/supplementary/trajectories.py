"""Compare the two degree-4 controllers, starting from the same physical state."""

import argparse

import numpy as np
from matplotlib.figure import Figure

from controllers import paper_controllers
from maglev.numerics import compile_feedback
from maglev.results import LABELS
from maglev.plotting import STYLES
from maglev.simulation import STATUS, simulate
from reproduce import RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gap-mm", type=float, default=20.20, help="initial gap in mm")
    args = parser.parse_args()
    gap = args.gap_mm / 1000
    model, laws = paper_controllers()
    output = RESULTS / "trajectories"
    output.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(7, 7), layout="constrained")
    axes = fig.subplots(4, 1, sharex=True)
    labels = ["Gap [mm]", "Velocity [m/s]", "Current [A]", "Coil voltage [V]"]
    targets = [model.reference[0]*1000, 0, model.reference[2], model.reference_voltage]
    for ax, label, target in zip(axes, labels, targets):
        ax.set_ylabel(label)
        ax.axhline(target, color="0.5", lw=0.8, ls=":")
        ax.grid(alpha=0.2)

    for name in ("sontag_N4", "gradient_N4"):
        color, style, _ = STYLES[name]
        if name == "gradient_N4":
            color = "#AA461B"  # Distinguish the curves where both inputs coincide.
        control = compile_feedback(model, laws[name])
        data = simulate(model, control, [gap], trajectories=True)
        time = data["time"]
        state = data["state"][0]
        status = STATUS[data["status"][0]]
        print(f"{LABELS[name]} at {args.gap_mm:g} mm, {status}, recovered={data['stable'][0]}")
        for ax, y in zip(axes, (1000*state[:, 0], state[:, 1], state[:, 2])):
            ax.plot(time, y, color=color, ls=style, label=LABELS[name])
        axes[3].stairs(data["voltage"][0], time, baseline=None, color=color, ls=style)
        np.savez_compressed(output / f"{name}.npz", **data)

    axes[0].set_title(f"Same degree-4 CLF, initial gap {args.gap_mm:g} mm")
    axes[0].legend()
    # Show the transient in detail. Both NPZ files retain the full horizon.
    axes[3].set_xlim(0, .35)
    axes[3].set_xlabel("Time [s]")
    fig.savefig(output / "trajectories.pdf")
    print(f"Saved trajectories and plot in {output}")


if __name__ == "__main__":
    main()
