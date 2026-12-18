"""Figure 4. FTL trace, pooled A/C probing and Rfam tRNA tiles."""

import numpy as np

from benchmarks import tables

from .style import BLUE, EDGE, GRAY, ICE, INK, MIST, PALE, RED, WHITE, Canvas


def transcript(c):
    trace, direct = tables.ftl()
    c.label(0, 2.4, "A   Human FTL mRNA")
    c.line(48, 2.5, 54, 2.5, RED, 1.3)
    c.text(56, 2.5, "Opening energy", 7.3, RED)
    c.line(81, 2.5, 87, 2.5, GRAY, 1.2, "--")
    c.text(89, 2.5, "Null mean", 7.3, GRAY)
    c.line(107, 2.5, 113, 2.5, BLUE, 1.3)
    c.text(115, 2.5, "Model z", 7.3, BLUE)
    c.key(129, 2.5, "1,000 shuffles (±1 SE)", RED, "D", None, WHITE)
    energy = c.axes(16.5, 11, 160.8, 23.2)
    score = c.axes(16.5, 36.3, 160.8, 23.8)
    start, stop = trace.cds_start1.iloc[0], trace.cds_end1.iloc[0]
    for ax in (energy, score):
        ax.set_xlim(1, 871)
        ax.axvspan(start, stop, color=PALE, zorder=0, lw=0)
        ax.set_xticks(np.arange(100, 871, 100))
        for x in (start, stop):
            ax.axvline(x, c=EDGE, lw=0.7, ls=":")
        for x, color in [(40, BLUE), (689, RED)]:
            ax.axvline(x, c=color, lw=0.8, ls=":", alpha=0.72)
    for x, label in [(100, "5′ UTR"), (463, "Coding sequence"), (799, "3′ UTR")]:
        c.center(16.5 + 160.8 * (x - 1) / 870, 8.1, label, 7.3, GRAY, True)
    energy.set(ylim=(0, 1.01), yticks=[0, 0.4, 0.8])
    energy.tick_params(axis="x", labelbottom=False, bottom=False)
    energy.set_ylabel("kcal mol⁻¹ nt⁻¹")
    energy.plot(trace.pos1, trace.mu, ls="--", c=GRAY, lw=1.1)
    energy.plot(trace.pos1, trace.e, c=RED, lw=1.1)
    score.set(ylim=(-2.8, 5.25), yticks=[-2, 0, 2, 4])
    score.axhline(0, c=GRAY, lw=0.6, ls=":")
    score.set_ylabel("z-score")
    score.plot(trace.pos1, trace.z, color=BLUE, lw=1.1)
    score.errorbar(
        direct.b,
        direct.z_shuf,
        yerr=direct.se_z_shuf,
        fmt="D",
        ms=4,
        markerfacecolor=WHITE,
        mec=RED,
        mew=1,
        ecolor=RED,
        elinewidth=0.9,
        capsize=1.4,
        zorder=5,
    )
    score.set_xlabel("End position of each 30-nt interval along FTL mRNA (nt)")
    for ax, field, end, position, align in [
        (energy, "e", 40, (93, 0.865), "left"),
        (energy, "e", 689, (625, 0.875), "right"),
        (score, "z", 40, (95, 3.8), "left"),
        (score, "z", 689, (740, 3.6), "left"),
    ]:
        value = trace.loc[trace.pos1 == end, field].item()
        name, color = ("IRE", BLUE) if end == 40 else ("Exon 4", RED)
        label = f"{name}   {value:.3f}" if field == "e" else f"{name}   {value:+.2f}"
        ax.annotate(
            label,
            (end, value),
            xytext=position,
            fontsize=7.65,
            weight="bold",
            ha=align,
            va="center",
            color=color,
            arrowprops={"arrowstyle": "->", "color": color, "shrinkB": 4, "lw": 0.85},
        )


def probing(c):
    groups, base = tables.dms()
    c.label(0, 76.4, "B   DMS-seq at pooled A/C sites (u = 1)")
    ax = c.axes(14.5, 83, 68, 33.5)
    x = np.arange(len(groups))
    width = 0.35
    ax.bar(
        x - width / 2,
        groups.re,
        width,
        color=RED,
        edgecolor=WHITE,
        linewidth=0.55,
        label=r"Raw $-e$",
        zorder=3,
    )
    ax.bar(
        x + width / 2,
        groups.rzd,
        width,
        color=BLUE,
        edgecolor=WHITE,
        linewidth=0.55,
        label=r"RNAplfold-Z $-z$",
        zorder=3,
    )
    ax.set_ylim(0, 0.55)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.grid(True, axis="y", color=MIST, lw=0.65)
    ax.set_ylabel("Mean within-transcript\nSpearman ρ with DMS", fontsize=7.25)
    vivo, vitro, high = groups.n_transcripts
    ax.set_xticks(
        x,
        [
            f"In vivo\n({vivo:,} mRNAs)",
            f"In vitro\n({vitro:,} mRNAs)",
            f"In vitro\nhigh IQR ({high})",
        ],
        fontsize=7.05,
    )
    for i, group in enumerate(groups.itertuples()):
        ax.text(
            i - width / 2,
            group.re + 0.009,
            f"{group.re:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
            color=RED,
        )
        ax.text(
            i + width / 2,
            group.rzd + 0.009,
            f"{group.diff_zd_e:+.3f}\n({group.win_frac_zd_gt_e:.0%})",
            ha="center",
            va="bottom",
            fontsize=7.15,
            color=BLUE,
            weight="bold",
            linespacing=1.09,
        )
    z_pct = "<0.001%" if base.r2_base_zd < 1e-5 else f"{base.r2_base_zd:.3%}"
    ax.text(
        0.022,
        0.827,
        f"In vitro A/C identity\n$R^2$  {base.r2_base_e:.1%} → {z_pct}",
        transform=ax.transAxes,
        fontsize=6.75,
        ha="left",
        va="top",
        linespacing=1.2,
        bbox={"boxstyle": "round,pad=.23", "fc": PALE, "ec": EDGE, "lw": 0.55},
    )
    ax.legend(
        loc="upper left",
        frameon=False,
        ncol=2,
        fontsize=7.05,
        handlelength=1.1,
        handletextpad=0.45,
        columnspacing=1.1,
        borderaxespad=0.12,
    )


def trna(c):
    c.label(89.5, 76.4, "C   Rfam tRNAs on chromosomes 1–22 (u = 5)")
    same, anti = tables.trna()
    y = np.arange(len(same))
    colors = ["#8292A4", RED, "#CC6E63", BLUE]
    auc = c.axes(113.5, 83, 31.4, 33.5)
    enrichment = c.axes(149, 83, 28.2, 33.5)
    for ax, field, null in [(auc, "AUC", 0.5), (enrichment, "enrich_top1pct", 1)]:
        ax.barh(y, same[field], height=0.56, color=colors, edgecolor=WHITE, lw=0.45, zorder=3)
        ax.axvline(null, color=GRAY, lw=0.8, ls="--", zorder=1)
        ax.scatter(
            anti[field],
            y,
            s=18,
            facecolors=WHITE,
            edgecolors=INK,
            lw=0.9,
            label="Antisense",
            zorder=5,
            clip_on=False,
        )
        ax.set_ylim(-0.5, 3.55)
        ax.grid(True, axis="x", color=MIST, lw=0.65)
        for i, (value, control) in enumerate(zip(same[field], anti[field])):
            # Keep each AUROC label to the right of both the bar and control.
            pos = max(value, control) + 0.03 if ax is auc else max(0.31, value + 0.19)
            label = f"{value:.3f}" if ax is auc else f"{value:.1f}×"
            ax.text(
                pos,
                i,
                label,
                ha="left",
                va="center",
                fontsize=6.9,
                color=BLUE if i == 3 else INK,
                weight="bold" if i == 3 else "normal",
                bbox={"fc": WHITE, "ec": "none", "pad": 0},
            )
    auc.set_xlim(0.3, 0.84)
    auc.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7])
    auc.set_yticks(
        y,
        [
            r"Null mean ($\hat{\mu}$)",
            r"Raw energy ($e$)",
            r"GC-corrected $e$",
            r"RNAplfold-Z ($z$)",
        ],
        fontsize=7.05,
    )
    auc.get_yticklabels()[-1].set_color(BLUE)
    auc.get_yticklabels()[-1].set_weight("bold")
    auc.set_xlabel("AUROC")
    enrichment.set_xlim(0, 6.6)
    enrichment.set_xticks([0, 1, 2, 4, 6])
    enrichment.set_yticks([])
    enrichment.set_xlabel("Top-1% enrichment", fontsize=7.2)
    top = same.loc["mean_z5", "enrich_top01pct"]
    control = anti.loc["mean_z5", "enrich_top01pct"]
    enrichment.text(
        0.978,
        0.355,
        f"Top 0.1%   {top:.1f}×\n(antisense {control:.1f}×)",
        transform=enrichment.transAxes,
        ha="right",
        va="center",
        fontsize=6.45,
        color=BLUE,
        linespacing=1.15,
        bbox={"boxstyle": "round,pad=.18", "fc": ICE, "ec": EDGE, "lw": 0.55},
    )
    enrichment.legend(
        loc="lower right",
        fontsize=6.65,
        frameon=True,
        framealpha=1,
        edgecolor=EDGE,
        borderpad=0.28,
        handlelength=1.1,
        handletextpad=0.22,
        borderaxespad=0.15,
    )


def draw():
    c = Canvas(128)
    transcript(c)
    c.line(0, 72, 178, 72)
    probing(c)
    trna(c)
    return c.fig
