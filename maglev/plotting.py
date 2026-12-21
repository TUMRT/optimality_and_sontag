"""The three manuscript panels for unrestricted voltage.

Both a new sweep and the included paper archive use the same plotting code.
"""

from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from .results import LABELS, connected_mask

REFERENCE = "sontag_flatness"
# Color, line style and endpoint marker. Each polynomial pair shares a color.
DASHED = (0, (4.5, 2))
STYLES = {
    "LQR": ("#333333", (0, (1.2, 1.2)), "D"),
    "sontag_quadratic": ("#0072B2", "-", "o"),
    "sontag_flatness": ("#00845A", "-", "o"),
    "flatness_direct": ("#D55E00", DASHED, "^"),
    "sontag_N4": ("#239DC2", "-", "o"),
    "gradient_N4": ("#239DC2", DASHED, "s"),
    "sontag_N6": ("#793C92", "-", "o"),
    "gradient_N6": ("#793C92", DASHED, "s"),
}
PANEL_DIMENSIONS_MM = {
    "maglev_cost_overview": (83, 50),
    "maglev_cost_detail": (83, 45),
    "maglev_recovery_slice": (83, 80),
}
OVERVIEW_RATIO_LIMITS = (.9, 40)
DETAIL_RATIO_LIMITS = (.9, 1.3)
DETAIL_ASINH_WIDTH = .05
RECOVERY_ASINH_CENTER_MM = 12.
RECOVERY_ASINH_WIDTH_MM = 8.
RECOVERY_GAP_LIMITS_MM = (0., 135.)
RECOVERY_GAP_TICKS_MM = [0, 3, 12, 25, 50, 80, 135]


def detail_scale_forward(ratio):
    return np.arcsinh((np.asarray(ratio) - 1) / DETAIL_ASINH_WIDTH)


def detail_scale_inverse(coordinate):
    return 1 + DETAIL_ASINH_WIDTH * np.sinh(np.asarray(coordinate))


def recovery_scale_forward(gap_mm):
    return np.arcsinh((np.asarray(gap_mm) - RECOVERY_ASINH_CENTER_MM)
                     / RECOVERY_ASINH_WIDTH_MM)


def recovery_scale_inverse(coordinate):
    return RECOVERY_ASINH_CENTER_MM + RECOVERY_ASINH_WIDTH_MM * np.sinh(np.asarray(coordinate))


def _check_paper_grid(data):
    """Check that the axes, line segments and choice of denominator are valid."""
    gap = data["initial_gap"]
    np.testing.assert_allclose(gap, np.arange(1, 2701) * 5e-5, rtol=0, atol=3e-17)
    np.testing.assert_array_equal(data["names"], list(LABELS))
    lengths = {}
    for name in data["names"]:
        connected = connected_mask(gap, data[name + "__stable"])
        if not connected.any():
            raise ValueError(f"{name} did not recover at the target")
        np.testing.assert_array_equal(data[name + "__connected"], connected, err_msg=name)
        lengths[name] = np.ptp(gap[connected])
    if max(lengths, key=lengths.get) != REFERENCE:
        raise ValueError("The paper uses design 3 as the widest connected recovery interval")


def ratios(data, name):
    """Return cost ratios and masks for the paired interval and isolated points."""
    gap = data["initial_gap"]
    numerator, denominator = data[name + "__cost"], data[REFERENCE + "__cost"]
    paired = (
        data[name + "__stable"] & data[REFERENCE + "__stable"]
        & (data[name + "__status"] == 0) & (data[REFERENCE + "__status"] == 0)
    )
    available = (
        paired & np.isfinite(numerator) & np.isfinite(denominator)
        & (numerator > 0) & (denominator > 0)
    )
    ratio = np.full(gap.shape, np.nan)
    np.divide(numerator, denominator, out=ratio, where=available)
    # Both costs vanish at the equilibrium. The open circle shows the limit.
    origin = paired & np.isclose(gap, .012, rtol=0, atol=1e-14)
    ratio[origin] = 1.
    available |= origin
    main = available & data[name + "__connected"] & data[REFERENCE + "__connected"]
    return ratio, main, available & ~main


def endpoint_indices(data, name, ratio=None):
    """The controller's own endpoints, optionally requiring paired recovery."""
    indices = np.flatnonzero(data[name + "__connected"])[[0, -1]]
    if ratio is not None:
        indices = indices[np.isfinite(ratio[indices])]
    return indices


def decorate(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D8DBDF", linewidth=.4)
    ax.grid(axis="x", color="#E8EAED", linewidth=.35)
    ax.tick_params(length=2.5, width=.55, pad=2)
    for spine in ax.spines.values():
        spine.set_color("#555555")
        spine.set_linewidth(.6)


def _save(fig, name, output):
    # Omit timestamps so repeated renders from the same data are comparable.
    fig.savefig(output / (name + ".pdf"), metadata={
        "Title": name.replace("_", " "),
        "Subject": "Unrestricted-voltage MagLev initial-gap sweep",
        "Creator": "maglev.plotting",
        "CreationDate": None,
    })


def _cost_plot(data, output, names, suffix, *, detail):
    name = "maglev_cost_detail" if detail else "maglev_cost_overview"
    width, height = PANEL_DIMENSIONS_MM[name]
    fig = Figure(figsize=(width / 25.4, height / 25.4))
    ax = fig.subplots()
    fig.subplots_adjust(left=.175, right=.975, bottom=.225 if detail else .203,
                        top=.88 if detail else .896)
    gap = 1000 * data["initial_gap"]
    ax.axhline(1, color="#999999", linewidth=.55, zorder=1)
    ax.axvline(12, color="#777777", linewidth=.55, linestyle=(0, (2, 3)), zorder=1)
    # Draw LQR on top of Quadratic Sontag where their curves overlap.
    for controller in [names[1], names[0], *names[2:]]:
        color, style, marker = STYLES[controller]
        ratio, main, islands = ratios(data, controller)
        ax.plot(gap, np.where(main, ratio, np.nan), color=color, linestyle=style,
                linewidth=1.1 if controller != REFERENCE else 1.35, zorder=3)
        ax.plot(gap[islands], ratio[islands], linestyle="none", marker="o",
                markersize=.8, markeredgewidth=0, color=color, alpha=1, zorder=2)
        # Mark the controller's own boundaries wherever a paired cost exists.
        endpoints = endpoint_indices(data, controller, ratio)
        ax.plot(gap[endpoints], ratio[endpoints], linestyle="none", marker=marker,
                markersize=4.5, markeredgewidth=.45, markeredgecolor="white",
                markerfacecolor=color, zorder=6)
    ax.plot(12, 1, marker="o", markersize=3.2, markeredgewidth=.65,
            markerfacecolor="white", markeredgecolor="#222222", linestyle="none", zorder=8)
    ax.set_xlabel(r"Initial gap $s_0$ [mm]", labelpad=2)
    ax.set_ylabel(r"$J_{T,h}/J_{T,h}^{(3)}$", labelpad=2)
    if detail:
        ax.set_xlim(.5, 30)
        ax.set_xticks([.5, 12, 20, 30], ["0.5", "12", "20", "30"])
        ax.set_yscale("function", functions=(detail_scale_forward, detail_scale_inverse))
        ax.set_ylim(*DETAIL_RATIO_LIMITS)
        ax.set_yticks([.9, .95, 1, 1.05, 1.1, 1.3],
                     ["0.90", "0.95", "1", "1.05", "1.10", "1.30"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title("(c)", loc="left", pad=3, fontsize=8, fontweight="bold")
    else:
        ax.set_xlim(0, 135)
        ax.set_xticks([0, 40, 80, 135])
        ax.set_yscale("log")
        ax.set_ylim(*OVERVIEW_RATIO_LIMITS)
        ax.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30]))
        ax.set_yticklabels(["1", "3", "10", "30"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title("(b)", loc="left", pad=3, fontsize=8, fontweight="bold")
    decorate(ax)
    ax.get_xticklabels()[-1].set_horizontalalignment("right")
    _save(fig, name + suffix, output)


def _recovery_plot(data, output, names, suffix):
    width, height = PANEL_DIMENSIONS_MM["maglev_recovery_slice"]
    fig = Figure(figsize=(width / 25.4, height / 25.4))
    ax = fig.subplots()
    fig.subplots_adjust(left=.09, right=.975, bottom=.18, top=.615)
    gap = 1000 * data["initial_gap"]
    rows = np.arange(len(names))[::-1]
    handles = []
    for number, (y, controller) in enumerate(zip(rows, names), 1):
        color, style, marker = STYLES[controller]
        ax.axhline(y, color="#DDDFE2", lw=.5, zorder=0)
        mask = data[controller + "__connected"]
        indices = np.flatnonzero(mask)
        # There are no interior failures in the connected mask.
        ax.plot(gap[indices], np.full(indices.size, y), color=color, lw=2.3,
                solid_capstyle="butt", zorder=2)
        islands = data[controller + "__stable"] & ~mask
        ax.plot(gap[islands], np.full(islands.sum(), y), linestyle="none", marker="o",
                markersize=.8, markeredgewidth=0, color=color, alpha=1, zorder=3)
        endpoints = endpoint_indices(data, controller)
        # Keep the complete marker at the 0.2 mm endpoint near the frame.
        ax.plot(gap[endpoints], np.full(endpoints.size, y), linestyle="none",
                marker=marker, markersize=3.8, markeredgewidth=.45,
                markeredgecolor="white", markerfacecolor=color, zorder=6,
                clip_on=False)
        label = LABELS[controller].replace("N=4", "$N=4$").replace("N=6", "$N=6$")
        handles.append(Line2D([], [], color=color, linestyle=style, linewidth=1.25,
                              marker=marker, markersize=3.8, markeredgecolor="white",
                              markeredgewidth=.4, label=f"{number}  {label}"))
    ax.axvline(RECOVERY_ASINH_CENTER_MM, color="#555555", lw=.55,
               linestyle=(0, (2, 3)), zorder=1)
    ax.set_xscale("function", functions=(recovery_scale_forward, recovery_scale_inverse))
    ax.set_xlim(*RECOVERY_GAP_LIMITS_MM)
    ax.set_ylim(-.7, len(names) - .3)
    ax.set_xticks(RECOVERY_GAP_TICKS_MM, [str(value) for value in RECOVERY_GAP_TICKS_MM])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(rows, range(1, len(names) + 1))
    decorate(ax)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.grid(axis="y", visible=False)
    ax.get_xticklabels()[-1].set_horizontalalignment("right")
    ax.set_xlabel(r"Initial gap $s_0$ [mm]", labelpad=3)
    ax.set_title("Recovered gap regions", fontsize=8, pad=3)
    ax.set_title("(a)", loc="left", pad=3, fontsize=8, fontweight="bold")
    # Matplotlib fills each legend column downward.
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .99),
               ncol=2, frameon=False, handlelength=1.35, handletextpad=.4,
               columnspacing=.8, labelspacing=.42, borderaxespad=0, fontsize=8)
    _save(fig, "maglev_recovery_slice" + suffix, output)


def render(data, output_dir, *, reduced=False):
    """Write all three PDFs. Optionally add a second set omitting designs 7 and 8."""
    _check_paper_grid(data)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    variants = [("", list(LABELS))]
    if reduced:
        variants.append(("_without_n6", list(LABELS)[:6]))

    with rc_context({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 8,
        "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "path.simplify": False, "savefig.transparent": False,
    }):
        for suffix, names in variants:
            _recovery_plot(data, output, names, suffix)
            _cost_plot(data, output, names, suffix, detail=False)
            _cost_plot(data, output, names, suffix, detail=True)
