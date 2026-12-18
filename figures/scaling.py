"""Figure 3. Filled symbols show measurements. Open symbols show projections."""

import numpy as np

from benchmarks.tables import scaling

from .style import BLUE, GRAY, GREEN, ICE, MINT, RED, WHITE, Canvas, log_grid

YEAR = 365.25 * 86400


def time_series(ax, color, x, y, estimates, time_column):
    # Connect the final measured point to the projections with a dashed line.
    estimated_x = [x[-1]] + [row.scored_sites for row in estimates]
    estimated_y = [y[-1]] + [row[time_column] for row in estimates]
    ax.plot(estimated_x, estimated_y, "--", lw=1.2, c=color)
    ax.plot(estimated_x[1:], estimated_y[1:], "o", ms=4.7, mew=1.05, mec=color, mfc=WHITE)
    ax.plot(x, y, "o-", lw=1.45, ms=3.7, mec=color, mfc=color, c=color, mew=0.25)


def runtime(c, direct, one, anchors):
    two = anchors.loc["canonical_mrna_2kb_w300_u30"]
    mane = anchors.loc["human_mane_select_19363tx_w300_u30"]
    genome = anchors.loc["human_genome_chr1_22_2strand_w300_u30"]
    c.label(0, 2.4, "A   Single-core CPU time")
    c.key(0, 8.5, "1,000 shuffles per site", RED)
    c.key(41, 8.5, "RNAplfold-Z", BLUE)
    c.key(69, 8.5, "Estimate", GRAY, "o", "--", WHITE)
    ax = c.axes(14.5, 13, 89.3, 46)
    ax.set(xscale="log", yscale="log", xlim=(0.5, 2.0e10), ylim=(0.045, 2.5e13))
    ax.set_xticks(10.0 ** np.arange(0, 11, 2))
    ax.set_yticks(
        [1, 60, 3600, 86400, YEAR, 100 * YEAR, 10000 * YEAR],
        ["1 s", "1 min", "1 h", "1 day", "1 yr", "100 yr", "10⁴ yr"],
    )
    ax.set_xlabel("Number of scored sites")
    log_grid(ax)
    time_series(
        ax,
        RED,
        direct.n_sites.values,
        direct.cum_cpu_s.values,
        [two, mane, genome],
        "n10_k1000_cpu_s",
    )
    # The first u-1 positions cannot be ends of complete intervals.
    time_series(
        ax,
        BLUE,
        one.length_nt.values - 29,
        one.total_cpu_s.values,
        [mane, genome],
        "model_total_cpu_s",
    )
    shuffling_hours = two.n10_k1000_cpu_s / 3600
    years = round(genome.n10_k1000_cpu_s / YEAR, -3)
    ax.text(1, 14, f"{direct.cum_cpu_s.iloc[0] / 60:.1f} min", fontsize=7.1, color=RED)
    ax.text(
        8.7,
        17000,
        f"{direct.cum_cpu_s.iloc[-1] / 60:.0f} min",
        fontsize=7.1,
        color=RED,
        ha="center",
    )
    ax.text(
        1840, 1.7e6, f"{shuffling_hours:.0f} h", fontsize=7.3, color=RED, ha="right", weight="bold"
    )
    ax.text(
        genome.scored_sites,
        genome.n10_k1000_cpu_s * 2.7,
        f"Human chromosomes 1–22   ≈{years:,.0f} yr",
        ha="right",
        color=RED,
        fontsize=7.15,
        weight="bold",
    )
    ax.text(
        genome.scored_sites * 1.22,
        genome.model_total_cpu_s * 0.023,
        f"{genome.model_total_cpu_s / 3600:.0f} h",
        ha="right",
        color=BLUE,
        fontsize=7.4,
        weight="bold",
    )
    ax.text(
        mane.scored_sites * 0.86,
        mane.model_total_cpu_s * 8,
        "MANE",
        ha="right",
        color=GRAY,
        fontsize=7.2,
    )
    ax.text(2600, 0.17, f"{two.model_total_cpu_s:.1f} s", color=BLUE, fontsize=7.4, weight="bold")
    ax.text(230, 0.18, f"{one.total_cpu_s.iloc[0]:.2f} s", color=BLUE, fontsize=7.2, ha="right")
    ax.annotate(
        "",
        xy=(1971, 2.75e5),
        xytext=(1971, 1.8),
        arrowprops={"arrowstyle": "<->", "color": GRAY, "lw": 0.82},
    )
    ax.text(3370, 490, "2 kb", va="center", color=GRAY, fontsize=7.4, weight="bold")
    speedup = round(two.n10_k1000_cpu_s / two.model_total_cpu_s, -4)
    c.box(0, 71, 105.5, 10.8, ICE)
    c.text(
        2.5,
        74.1,
        f"2-kb RNA, {two.scored_sites:,} sites    /    Estimated {speedup:,.0f}-fold speedup",
        7.4,
        BLUE,
        True,
    )
    c.text(
        2.5,
        78.7,
        f"RNAplfold-Z took {two.model_total_cpu_s:.1f} s. The shuffle estimate is {shuffling_hours:.0f} CPU-h.",
        7.3,
        BLUE,
    )


def overhead(c, one, three, cost):
    c.label(110, 2.4, "B   Scoring time vs. folding time")
    c.key(110, 8.5, "u = 30", BLUE)
    c.key(137, 8.5, "u = 1, 5, 30", GREEN, "s", "--")
    ax = c.axes(124, 13, 52.8, 46)
    ax.set(xscale="log", xlim=(405, 1.65e6), ylim=(0, 43))
    ax.set_xticks([1e3, 1e4, 1e5, 1e6], ["1 kb", "10 kb", "100 kb", "1 Mb"])
    ax.set_yticks([0, 10, 20, 30, 40], ["0%", "10%", "20%", "30%", "40%"])
    log_grid(ax)
    ax.set_xlabel("Sequence length")
    for color, data, mark, position in [
        (GREEN, three, "s--", (4.2e5, 14)),
        (BLUE, one, "o-", (1.6e5, 1.35)),
    ]:
        ax.plot(data.length_nt, data.overhead_pct_of_fold_cpu, mark, color=color, ms=3.3, lw=1.4)
        value = data[data.length_nt == 1_000_000].overhead_pct_of_fold_cpu.item()
        ax.annotate(
            f"{value:.1f}%",
            xy=(1e6, value),
            xytext=position,
            ha="center",
            va="center",
            color=color,
            fontsize=7.4,
            weight="bold",
            arrowprops={"arrowstyle": "-", "lw": 0.7, "color": color, "shrinkB": 2.8},
        )
    # This is the separate three-length cluster run, not the single-core projection.
    c.box(109, 71, 69, 10.8, MINT)
    c.text(111.4, 74.1, "Chr. 1–22 on the cluster, three lengths", 7.25, GREEN, True)
    hours = cost["cpu_h"]["total"]
    ratio = cost["scoring_over_rnaplfold"]["cpu"]
    c.text(111.4, 78.7, f"{hours:,.1f} CPU-h measured, {ratio:.1%} overhead", 7.25, GREEN)


def draw():
    c = Canvas(82)
    direct, one, three, anchors, cost = scaling()
    runtime(c, direct, one, anchors)
    overhead(c, one, three, cost)
    return c.fig
