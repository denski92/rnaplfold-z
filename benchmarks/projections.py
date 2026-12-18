"""Recompute the CPU projections from timing measurements and length histograms."""

import numpy as np
import pandas as pd

from . import DATA

FOLDER = DATA / "scaling"


def piece_counts(lengths, W, u):
    """Count local refolds of each size, including a two-base margin at either end."""
    counts = np.zeros(2 * W - u + 5, dtype=np.int64)
    for n, copies in lengths.items():
        # Interval starts are zero-based. The union of covering windows extends
        # W-u bases on each side, clipped at the actual transcript ends.
        start = np.arange(n - u + 1)
        pad = W - u + 2
        sizes = np.minimum(n, start + u + pad) - np.maximum(0, start - pad)
        counts += copies * np.bincount(sizes, minlength=len(counts))
    return pd.Series(counts[counts > 0], index=np.flatnonzero(counts))


def shuffle_rate(W, L, u):
    """Average CPU time per draw across distinct sites with the same piece size."""
    rows = pd.read_table(FOLDER / "scaling_shuffles.tsv")
    rows = rows[(rows.W == W) & (rows.L == L) & (rows.u == u)]
    # At b=1000 the same site was run with several K. Pool it before
    # averaging over sites so it has the same weight as any other site.
    sites = rows.groupby(["piece_len", "b"])[["total_cpu_s", "K"]].sum()
    return (sites.total_cpu_s / sites.K).groupby("piece_len").mean()


def direct_seconds(rate, pieces):
    lengths = pieces.index.to_numpy()
    cost = np.interp(lengths, rate.index, rate)
    short = lengths < rate.index[0]
    if short.any():
        # Very short transcripts fall below the shortest timed fragment.
        slope, intercept = np.polyfit(rate.index, rate, 1)
        estimate = slope * lengths[short] + intercept
        proportional = rate.iloc[0] * lengths[short] / rate.index[0]
        cost[short] = np.where(estimate > 0, estimate, proportional)
    return 1000 * (pieces.values @ cost)


def model_seconds(lengths, W, L, us):
    rows = pd.read_table(FOLDER / "scaling_lengths.tsv")
    measured = rows[
        (rows.W == W)
        & (rows.L == L)
        & (rows.u_set == us)
        & (rows.seq_source == "synthetic_markov_50gc")
        & (rows["mode"] == "direct")
    ]
    measured = measured.sort_values("length_nt")
    x = measured.length_nt.to_numpy()
    y = (measured.fold_cpu_s + measured.overhead_cpu_s).to_numpy()
    # Below the grid scale from the shortest RNA. Beyond it continue the last slope.
    n = lengths.index.to_numpy()
    seconds = np.interp(n, np.r_[0, x], np.r_[0, y])
    seconds += np.maximum(n - x[-1], 0) * (y[-1] - y[-2]) / (x[-1] - x[-2])
    return lengths.values @ seconds


def verify(anchors, acgu):
    """Check estimates within the precision of the six-significant-digit TSV files."""
    hist = pd.read_table(FOLDER / "length_histograms.tsv.gz")
    cohorts = {key: g.set_index("nt")["count"] for key, g in hist.groupby("cohort")}
    rate = shuffle_rate(300, 150, 30)
    for name, length in [("canonical_mrna_2kb_w300_u30", 2000), ("ftl_mrna_871nt_w300_u30", 871)]:
        cost = direct_seconds(rate, piece_counts({length: 1}, 300, 30))
        np.testing.assert_allclose(cost, anchors.loc[name].n10_k1000_cpu_s, rtol=1e-5)

    # The paper also projects u=30 across the in vitro cohort at the shared
    # scaling setting. The actual probing comparison below uses W=L=400, u=1.
    vitro = cohorts["vitro"]
    model_minutes = model_seconds(vitro, 300, 150, "30") / 60
    direct_years = direct_seconds(rate, piece_counts(vitro, 300, 30)) / (365.25 * 86400)
    np.testing.assert_equal((round(model_minutes), round(direct_years)), (21, 17))

    mane = cohorts["MANE"]
    np.testing.assert_equal((mane.sum(), mane.index.to_numpy() @ mane.values), (19363, 71545627))
    mane_seconds = direct_seconds(rate, piece_counts(mane, 300, 30))
    for label, us in [("u30", "30"), ("u1_5_30", "1,5,30")]:
        row = anchors.loc[f"human_mane_select_19363tx_w300_{label}"]
        np.testing.assert_allclose(
            model_seconds(mane, 300, 150, us), row.model_total_cpu_s, rtol=1e-5
        )
        np.testing.assert_allclose(mane_seconds, row.n10_k1000_cpu_s, rtol=1e-5)
        # Genome projections use the 1 Mb padded run and an interior cost per
        # unambiguous base. The direct comparator always uses only u=30.
        frame = pd.read_table(FOLDER / "scaling_lengths.tsv")
        mb = frame[(frame.u_set == us) & frame["mode"].str.startswith("piecewise")].iloc[0]
        row = anchors.loc[f"human_genome_chr1_22_2strand_w300_{label}"]
        np.testing.assert_allclose(acgu / 1e6 * mb.total_cpu_s, row.model_total_cpu_s, rtol=1e-5)
        np.testing.assert_allclose(acgu * 1000 * rate.iloc[-1], row.n10_k1000_cpu_s, rtol=1e-5)

    for cohort, W in [("vitro", 400), ("vivo", 300)]:
        lengths = cohorts[cohort]
        rate = shuffle_rate(W, W, 1)
        for label, pieces in [
            ("probed_ac", cohorts[cohort + "_probed"]),
            ("all_nt", piece_counts(lengths, W, 1)),
        ]:
            row = anchors.loc[f"dms_seq_in{cohort}_{lengths.sum()}tx_{label}_w{W}_u1"]
            np.testing.assert_equal(pieces.sum(), row.scored_sites)
            np.testing.assert_allclose(
                model_seconds(lengths, W, W, "1"), row.model_total_cpu_s, rtol=1e-5
            )
            np.testing.assert_allclose(direct_seconds(rate, pieces), row.n10_k1000_cpu_s, rtol=1e-5)
