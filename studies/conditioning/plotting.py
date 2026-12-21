"""One panel for each question about numerical reliability."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg.lapack import dlamch


def plot(rows, path):
    with plt.rc_context({"font.family": "serif", "font.size": 10}):
        fig, axes = plt.subplots(3, 1, figsize=(7, 8), layout="constrained")
        for mode, color, label in (("physical", "#D55E00", "Physical coordinates"),
                                   ("scaled", "#0072B2", "Riccati scaling")):
            data = [row for row in rows if row["coordinates"] == mode and not row["failure"]]
            for ax, key in zip(axes, ("condition_1", "relative_error_inf", "coefficient_inf")):
                samples = [row for row in data if row[key] is not None]
                if not samples:
                    continue
                x = [row["degree"] for row in samples]
                # Coefficients approach 10**308. Keep the plot in log space
                # so the locator cannot overflow when adding a margin.
                y = [np.log10(row[key]) if row[key] > 0 else np.nan for row in samples]
                ax.plot(x, y, color=color, label=label, linewidth=1.5)
                ax.scatter(x[-1], y[-1], s=20, color=color, zorder=3)
                if key == "coefficient_inf" and any(row["failure"] and row["coordinates"] == mode
                                                     for row in rows):
                    ax.annotate(f"Last finite N = {x[-1]}", (x[-1], y[-1]), color=color,
                                xytext=(8, -6), textcoords="offset points", ha="left")

        axes[0].axhline(-np.log10(dlamch("E")), color="#555555", linestyle="--", label="Warning threshold")
        axes[0].legend(loc="upper left", frameon=False, fontsize=9)
        axes[1].axhline(-2, color="#555555", linestyle="--", linewidth=1)
        axes[1].annotate("1% relative error", (0.02, -2), fontsize=9, color="#555555",
                         xycoords=axes[1].get_yaxis_transform(), va="top",
                         xytext=(0, -3), textcoords="offset points")
        titles = ["Condition estimate for the coefficient equation",
                  "Error against the 160-bit reference in a common scaled basis",
                  "Coefficient magnitude in each solve’s own coordinates"]
        labels = [r"$\widehat{\kappa}_1$", "Relative $\\infty$-norm error", r"$\|c_N\|_\infty$"]
        for ax, title, label in zip(axes, titles, labels):
            ax.set_title(title, fontsize=11, loc="left")
            ax.set_ylabel(label)
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=5))
            ax.yaxis.set_major_formatter(r"$10^{{{x:.0f}}}$")
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=8))
            ax.grid(True, color="#E5E5E5", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        axes[-1].set_xlabel("Homogeneous degree $N$")
        fig.savefig(path)
        plt.close(fig)
