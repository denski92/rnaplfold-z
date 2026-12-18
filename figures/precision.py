"""Figure 2. Accuracy, equivalent shuffle count and calibration."""

import json

import numpy as np

from benchmarks.precision import PRECISION, calibration, load_sites

from .style import BLUE, GRAY, GREEN, INK, MIST, RED, SKY, WHITE, Canvas, log_grid

GROUPS = {
    "ecoli": "E. coli",
    "bsub": "B. subtilis",
    "saureus": "S. aureus",
    "strepto": "S. coelicolor",
    "mjann": "M. jannaschii",
    "hvolc": "H. volcanii",
    "rnavirus": "RNA viruses",
    "yeast": "S. cerevisiae",
    "dicty": "D. discoideum",
    "plasmodium": "P. falciparum",
    "arabidopsis": "A. thaliana",
    "rice": "O. sativa",
    "worm": "C. elegans",
    "fly": "D. melanogaster",
    "zebrafish": "D. rerio",
    "chicken": "G. gallus",
    "mouse": "M. musculus",
}


def human_sites(c, human):
    r = human.model_z.corr(human.ref_z)
    c.label(0, 2.6, f"A   {len(human)} human sites   ($r = {r:.4f}$)")
    c.text(0, 8, "Model minus 1,000-shuffle reference", 7.4, GRAY)
    c.text(85, 8, "Median |Δz|", 7.1, GRAY, True, "right")
    ax = c.axes(21, 11, 45.5, 24.5)
    ax.set(xlim=(-0.54, 0.18), ylim=(-0.5, 2.5))
    ax.axvline(0, color=GRAY, lw=0.9, ls="--")
    ax.set_xticks([-0.5, -0.3, -0.1, 0, 0.1])
    ax.set_yticks([2, 1, 0], ["Interior (420)", "5′ end (60)", "3′ end (60)"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)
    # Jitter only the vertical positions. The x coordinate is the signed error.
    rng = np.random.default_rng(20261217)
    for i, (zone, color) in enumerate([("interior", BLUE), ("end5", GREEN), ("end3", SKY)]):
        errors = human.loc[human.zone == zone, "diff"].values
        y = 2 - i
        ax.axhline(y, color=MIST, lw=0.6, zorder=0)
        ax.scatter(
            errors,
            y + rng.uniform(-0.305, 0.305, len(errors)),
            s=6.2,
            color=color,
            alpha=0.44 if i else 0.29,
            edgecolors="none",
        )
        ax.plot([np.median(errors)], [y], marker="D", ms=4.5, mew=0.55, mec=WHITE, color=INK)
        c.center(76.5, 11 + 24.5 / 3 * (i + 0.5), f"{np.median(abs(errors)):.3f}", 7.9, color, True)
    ax.set_xlabel(r"Signed difference  $\Delta z$")


def equivalence(c):
    summary = json.loads((PRECISION / "summary_ext6k.json").read_text())
    counts, errors = np.array(summary["curve"]).T
    crossing = summary["kstar_median_curve_exact"]
    model_error = summary["model_median_abs_err_z_vs_ref3000"]
    c.label(92, 2.6, "B   Equivalent shuffle count")
    c.text(92, 8, "420 human interior sites, 3,000-shuffle reference", 7.4, GRAY)
    ax = c.axes(108, 11, 68, 24.5)
    ax.set(xscale="log", yscale="log", xlim=(8, 3600), ylim=(0.016, 0.345))
    ax.set_xticks([10, 30, 100, 300, 1000, 3000], ["10", "30", "100", "300", "1,000", "3,000"])
    ax.set_yticks([0.02, 0.05, 0.1, 0.3], ["0.02", "0.05", "0.10", "0.30"])
    log_grid(ax)
    ax.plot(counts, errors, "-o", lw=1.35, ms=3.0, color=RED)
    ax.axhline(model_error, color=BLUE, lw=1.15, ls="--")
    ax.vlines(crossing, 0.016, model_error, linestyles=":", colors=BLUE, lw=0.9)
    ax.plot(crossing, model_error, "o", mec=WHITE, mew=0.6, ms=5.8, color=BLUE)
    ax.text(65, 0.195, "Direct shuffling", fontsize=7.4, color=RED, weight="bold")
    ax.text(11, 0.033, f"Model  {model_error:.3f}", color=BLUE, weight="bold", fontsize=7.35)
    ax.annotate(
        f"{crossing:,.0f}",
        xy=(crossing, model_error),
        xytext=(1520, 0.087),
        ha="center",
        fontsize=8,
        color=BLUE,
        weight="bold",
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.8, "shrinkB": 3},
    )
    ax.set_xlabel("Shuffles per site")
    ax.set_ylabel(r"Median $|\Delta z|$")


def calibration_panel(c):
    c.label(0, 51.7, "C   Calibration on held-out Markov RNAs")
    ends, gc = calibration()
    c.key(15, 57.3, "5′ end", BLUE)
    c.key(36, 57.3, "3′ end", GREEN, "s", "--")
    c.key(64, 57.3, "GC bin", SKY, "D")
    for row, (column, label) in enumerate([("mz", "Mean z"), ("sd", "SD of z")]):
        left = c.axes(16, 61.2 + row * 22, 40.5, 18.5)
        right = c.axes(61, 61.2 + row * 22, 24, 18.5)
        for k, ax in enumerate((left, right)):
            ax.axhline(row, color=GRAY, lw=0.7, ls=":")
            ax.set_ylim(row - 0.031, row + 0.031)
            ax.set_yticks([row - 0.025, row, row + 0.025])
            ax.tick_params(axis="y", labelleft=(k == 0), length=1.6 if k == 0 else 0)
            ax.tick_params(axis="x", labelbottom=bool(row), length=1.7)
        left.set_ylabel(label, fontsize=7.25)
        right.spines["left"].set_visible(False)
        for end, color, marker, ls in [(5, BLUE, "o", "-"), (3, GREEN, "s", "--")]:
            data = ends[ends.end == end].sort_values("obin")
            left.plot(
                data.obin,
                data[column],
                ls=ls,
                lw=0.95,
                marker=marker,
                color=color,
                ms=3,
                mfc=color if end == 5 else WHITE,
                mew=0.8,
            )
        right.plot(range(len(gc)), gc[column], lw=0.95, marker="D", color=SKY, ms=3)
        left.set_xlim(-0.45, 10.45)
        left.set_xticks(
            [0, 2, 4, 6, 8, 10], ["0", "2", "5–9", "20–\n49", "100–\n199", "≥350"], fontsize=7
        )
        right.set_xlim(-0.55, 3.55)
        right.set_xticks(range(4), ["<35", "35–\n50", "50–\n65", ">65"], fontsize=7)
    c.center(36.2, 112, "Distance from end (nt)", 7.3)
    c.center(73, 112, "GC (%)", 7.3)


def generalization(c, others, human):
    errors = others.groupby("org")["diff"].apply(lambda v: v.abs().median()).sort_values()
    interior = human.loc[human.zone == "interior", "diff"].abs().median()
    c.label(92, 51.7, f"D   Generalization across {len(errors)} groups")
    c.text(92, 57.3, "30 sites per group", 7.3, GRAY)
    c.line(122, 57.3, 128, 57.3, GRAY, 1, "--")
    c.text(130, 57.3, f"Human interior  {interior:.3f}", 7.3, GRAY)
    ax = c.axes(118.5, 60.3, 57.5, 43.8)
    ax.set(xlim=(0.023, 0.052), ylim=(-0.6, 16.6))
    ax.axvline(interior, lw=1, ls="--", c=GRAY)
    ax.set_xticks(
        [0.025, 0.03, 0.035, 0.04, 0.045, 0.05],
        ["0.025", "0.030", "0.035", "0.040", "0.045", "0.050"],
    )
    ax.spines["left"].set_visible(False)
    ax.set_yticks(np.arange(len(errors)), [GROUPS[q] for q in errors.index], fontsize=7.0)
    ax.tick_params(axis="y", length=0, pad=4)
    for label in ax.get_yticklabels():
        if label.get_text() != "RNA viruses":
            label.set_fontstyle("italic")
    ax.hlines(range(len(errors)), 0.023, errors, color="#C1D5E7", lw=0.85)
    ax.plot(errors, range(len(errors)), "o", ms=3.35, color=BLUE)
    ax.set_xlabel("Median |Δz| vs. 1,000 shuffles", fontsize=7.35)


def draw():
    c = Canvas(114)
    sites = load_sites("kilo")
    sites["diff"] = sites.model_z - sites.ref_z
    human = sites[sites["set"] == "human_panels"]
    human_sites(c, human)
    equivalence(c)
    c.line(0, 47.5, 178, 47.5)
    calibration_panel(c)
    generalization(c, sites[sites["set"] == "nonhuman"], human)
    return c.fig
