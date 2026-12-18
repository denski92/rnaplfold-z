"""Small tables shared by the paper plots and validation checks."""

import json

import pandas as pd

from . import DATA


def scaling():
    """Keep measured time series distinct from the transcriptome and genome estimates."""
    folder = DATA / "scaling"
    direct = pd.read_table(folder / "scaling_multisite_shuffles.tsv")
    lengths = pd.read_table(folder / "scaling_lengths.tsv")
    # At 1 Mb the study timed both a single fold and padded pieces. The paper
    # plots the latter, matching the execution strategy of the genome scan.
    selected = lengths[
        (lengths.setting == "W300_L150")
        & (lengths.seq_source == "synthetic_markov_50gc")
        & ~((lengths.length_nt == 1_000_000) & (lengths["mode"] == "direct"))
    ]
    selected = selected.sort_values("length_nt")
    anchors = pd.read_table(folder / "scaling_anchors.tsv", index_col="anchor_id")
    cost = json.loads((DATA / "genome/cost_summary.json").read_text())
    return (
        direct[direct.n_sites.isin([1, 3, 10])],
        selected[selected.u_set == "30"],
        selected[selected.u_set == "1,5,30"],
        anchors,
        cost,
    )


def ftl():
    trace = pd.read_table(DATA / "examples/ftl_trace.tsv").dropna(subset=["e", "mu", "z"])
    checks = pd.read_table(DATA / "examples/ftl_1000_shuffles.tsv")
    return trace, checks


def dms():
    """The third bar pair is the top reactivity-IQR quartile in vitro."""
    strata = pd.read_table(DATA / "examples/dms_quality_strata.tsv").set_index(
        ["target", "stratum"]
    )
    bases = pd.read_table(DATA / "examples/dms_within_base.tsv").set_index(["target", "stratum"])
    groups = strata.loc[[("vivo", "all"), ("vitro", "all"), ("vitro", "react_iqr >= Q75")]]
    return groups, bases.loc[("vitro", "pooled_AC_all")]


def trna():
    table = pd.read_table(DATA / "genome/enrichment.tsv")
    nonrepeat = table[table.stratum == "nonrepeat"].set_index(["class", "score"])
    metrics = ["mean_mu5", "mean_e5", "e_gc_corrected5", "mean_z5"]
    return tuple(nonrepeat.loc[name].loc[metrics] for name in ("rfam_tRNA", "antisense_rfam_tRNA"))
