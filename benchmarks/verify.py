"""Validate the ISMB figures and report the scope of each comparison."""

import argparse
import json

import numpy as np
import pandas as pd

from rnaplfold_z import Model, fold, read_fasta

from . import DATA, ROOT, dms, precision, projections, tables


def check_scaling():
    direct, one, three, anchors, cost = tables.scaling()
    np.testing.assert_array_equal(np.round(direct.cum_cpu_s / 60, 1), [3.7, 11.6, 38.0])
    np.testing.assert_array_equal(one.length_nt, three.length_nt)
    np.testing.assert_equal(len(one), 8)
    for frame, expected in ((one, 2.8), (three, 7.9)):
        row = frame[frame.length_nt == 1_000_000].iloc[0]
        np.testing.assert_equal(round(100 * row.overhead_cpu_s / row.fold_cpu_s, 1), expected)
    two_kb = anchors.loc["canonical_mrna_2kb_w300_u30"]
    np.testing.assert_allclose(two_kb.model_total_cpu_s, one[one.length_nt == 2000].total_cpu_s)
    np.testing.assert_equal(round(two_kb.n10_k1000_cpu_s / 3600), 114)
    # Fold time is child CPU. Python total already includes inference and I/O.
    chunks = pd.read_table(DATA / "genome/cost_per_chunk.tsv.gz")
    np.testing.assert_equal(
        (len(chunks), chunks.task.nunique(), chunks.chunk.nunique()), (5774, 5774, 5774)
    )
    projections.verify(anchors, chunks.acgu.sum())
    for name, anchor in [
        ("MANE Select", "human_mane_select_19363tx_w300_u30"),
        ("Autosomes", "human_genome_chr1_22_2strand_w300_u30"),
    ]:
        row = anchors.loc[anchor]
        print(
            f"{name} projection, u=30, {row.model_total_cpu_h:,.1f} CPU-h, "
            f"{row.n10_k1000_cpu_s / (365.25 * 86400):,.0f} CPU-years for 1,000 shuffles"
        )
    total = (chunks.fold_cpu_s.sum() + chunks.python_cpu_s.sum()) / 3600
    overhead = chunks.score_cpu_s.sum() / chunks.fold_cpu_s.sum()
    np.testing.assert_allclose(total, cost["cpu_h"]["total"])
    np.testing.assert_allclose(overhead, cost["scoring_over_rnaplfold"]["cpu"])
    np.testing.assert_equal((round(total, 1), round(100 * overhead, 1)), (2385.5, 7.5))
    print(
        f"Recorded CPU times, {len(chunks):,} chunks, {total:,.1f} CPU-h, {overhead:.1%} overhead"
    )


def check_ftl(refold):
    seq = read_fasta(ROOT / "examples/ftl.fa")
    trace, direct = tables.ftl()
    np.testing.assert_array_equal(trace.pos1, np.arange(30, 872))
    if refold:
        energies = fold(seq, 300, 150, [30])
    else:
        # The archived trace is rounded to six significant digits.
        energies = {30: np.r_[np.full(29, np.nan), trace.e.to_numpy()]}
    result = Model().score(seq, energies, W=300, L=150)[30]
    for field in ("e", "mu", "sd", "z"):
        # FTL was originally folded with the ViennaRNA Python bindings.
        # RNAplfold -O and the saved trace round at different stages.
        tolerance = 3e-5 if field == "z" else 1.5e-6
        np.testing.assert_allclose(result[field][29:], trace[field], rtol=0, atol=tolerance)
    np.testing.assert_equal(np.count_nonzero(result["flags"][29:]), 0)
    with np.load(DATA / "examples/ftl_draws.npz") as archive:
        for site in direct.itertuples():
            draws = archive[str(site.b)]
            np.testing.assert_equal(len(draws), 1000)
            z = (site.e_shuf - draws.mean()) / draws.std(ddof=1)
            np.testing.assert_allclose(z, site.z_shuf, atol=1e-4, rtol=0)
            np.testing.assert_allclose(result["z"][site.b - 1], site.z_model, atol=1e-4, rtol=0)
    mode = "new fold" if refold else "saved energies"
    print(
        f"FTL ({mode}), 842 intervals, z at 40 and 689 = {result['z'][39]:+.2f}, {result['z'][688]:+.2f}"
    )


def check_summaries():
    groups, base = tables.dms()
    np.testing.assert_array_equal(groups.n_transcripts, [1271, 1055, 264])
    np.testing.assert_allclose(groups.rzd - groups.re, groups.diff_zd_e)
    np.testing.assert_allclose(groups.wins_zd_gt_e / groups.n_transcripts, groups.win_frac_zd_gt_e)
    np.testing.assert_array_equal(groups.diff_zd_e.round(3), [0.032, 0.056, 0.071])
    np.testing.assert_array_equal((100 * groups.win_frac_zd_gt_e).round(1), [81.4, 95.7, 98.1])
    np.testing.assert_array_equal(groups.wins_zd_gt_e, [1034, 1010, 259])
    np.testing.assert_array_equal(groups.re.round(3), [0.204, 0.255, 0.258])
    np.testing.assert_array_equal(groups.rzd.round(3), [0.236, 0.311, 0.329])
    np.testing.assert_equal(round(base.r2_base_e * 100, 1), 10.8)
    np.testing.assert_array_less(base.r2_base_zd * 100, 0.001)

    same, anti = tables.trna()
    n = json.loads((DATA / "genome/summary.json").read_text())["strata"]["nonrepeat"]
    np.testing.assert_equal(n, 52847569)
    for table in (same, anti):
        np.testing.assert_array_equal(table.positives, np.full(4, 214))
        np.testing.assert_allclose(table.base_rate, 214 / n)
    np.testing.assert_array_equal(same.AUC.round(3), [0.395, 0.518, 0.604, 0.672])
    np.testing.assert_equal(round(anti.loc["mean_z5"].AUC, 3), 0.620)
    for table, expected in ((same, [10, 1]), (anti, [3, 0])):
        row = table.loc["mean_z5"]
        hits = [
            row.enrich_top1pct * row.base_rate * (n // 100),
            row.enrich_top01pct * row.base_rate * (n // 1000),
        ]
        np.testing.assert_allclose(hits, expected, atol=1e-7)
    print("Saved Rfam summaries, 10/214 tRNA tiles in top 1% at u=5")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refold",
        action="store_true",
        help="Run RNAplfold on FTL instead of reading saved energies",
    )
    args = parser.parse_args()
    precision.verify()
    check_scaling()
    check_ftl(args.refold)
    dms.verify()
    check_summaries()


if __name__ == "__main__":
    main()
