"""Rescore prepared DMS-seq sites and bootstrap paired transcript correlations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rnaplfold_z import Model
from rnaplfold_z.features import clean_sequence

from . import DATA

FOLDER = DATA / "examples"
WINDOW = {"vitro": 400, "vivo": 300}


def correlations(energy, z, reactivity, minimum):
    """Spearman correlations of reactivity with accessibility. Ties get average ranks."""
    if len(reactivity) < minimum or np.ptp(reactivity) == 0:
        return np.nan, np.nan
    ranks = pd.DataFrame({"react": reactivity, "e": -energy, "z": -z}).rank()
    return np.corrcoef(ranks.to_numpy().T)[0, 1:]


def transcript(model, sequence, sites, window):
    """Use one-based ends for the input table and zero-based indices for arrays."""
    seq = clean_sequence(sequence)
    if len(seq) < 2 * window:
        return None
    pos = sites.end.to_numpy() - 1
    if not np.issubdtype(pos.dtype, np.integer) or (pos < 0).any() or (pos >= len(seq)).any():
        raise ValueError("DMS endpoints must be integers between 1 and transcript length")
    if sites.end.duplicated().any():
        raise ValueError("Expected one reactivity per position and condition")
    bases = np.frombuffer(seq.encode(), dtype="S1")[pos]
    if not np.isin(bases, [b"A", b"C"]).all():
        raise ValueError("DMS endpoints must correspond to A or C in the given transcript")
    energy = np.full(len(seq), np.nan)
    energy[pos] = sites.e
    result = model.score(seq, {1: energy}, W=window, L=window)[1]
    measured = sites.reactivity.to_numpy()
    valid = ((result["flags"][pos] & 31) == 0) & np.isfinite(measured)
    e, z, y = energy[pos][valid], result["z"][pos][valid], measured[valid]
    re, rzd = correlations(e, z, y, minimum=20)
    if not np.isfinite([re, rzd]).all():
        return None

    record = {"n": len(y), "iqr": np.ptp(np.percentile(y, [25, 75])), "re": re, "rzd": rzd}
    for base in "AC":
        subset = bases[valid] == base.encode()
        record["re_" + base], record["rzd_" + base] = correlations(
            e[subset], z[subset], y[subset], minimum=10
        )
    return record


def rescore(sequences, sites):
    model = Model()
    rows = []
    for (target, tid), group in sites.groupby(["target", "transcript"], sort=True):
        row = transcript(model, sequences[tid], group, WINDOW[target])
        if row is not None:
            rows.append(dict(target=target, transcript=tid, **row))
    return pd.DataFrame(rows)


def paired_summary(rows, suffix=""):
    """Resample transcripts in pairs, keeping the two scores for each RNA together."""
    pairs = rows[["re" + suffix, "rzd" + suffix]].dropna().to_numpy()
    rng = np.random.default_rng(20261116)
    n = len(pairs)
    indices = rng.integers(0, n, size=(1000, n))
    raw, model = pairs.T
    changes = model[indices].mean(axis=1) - raw[indices].mean(axis=1)
    lo, hi = np.quantile(changes, [0.025, 0.975])
    return {
        "n_transcripts": n,
        "wins_zd_gt_e": int((model > raw).sum()),
        "re": raw.mean(),
        "rzd": model.mean(),
        "diff_zd_e": (model - raw).mean(),
        "ci_zd_e_lo": lo,
        "ci_zd_e_hi": hi,
    }


def verify():
    rows = pd.read_table(FOLDER / "dms_transcripts.tsv.gz")
    quality = pd.read_table(FOLDER / "dms_quality_strata.tsv").set_index(["target", "stratum"])
    bases = pd.read_table(FOLDER / "dms_within_base.tsv").set_index(["target", "stratum"])

    def compare(observed, expected):
        for key, value in observed.items():
            # The cached RNAplfold text output has fewer digits than the in-memory
            # energies that were used for the published transcript correlations.
            tolerance = 0 if key in {"n_transcripts", "wins_zd_gt_e"} else 1e-6
            np.testing.assert_allclose(value, expected[key], rtol=0, atol=tolerance)

    for target, expected_sites in (("vitro", 1251874), ("vivo", 1265357)):
        group = rows[rows.target == target].sort_values("transcript")
        np.testing.assert_equal(group.n.sum(), expected_sites)
        summary = paired_summary(group)
        compare(summary, quality.loc[(target, "all")])
        high = group[group.iqr >= group.iqr.quantile(0.75)]
        compare(paired_summary(high), quality.loc[(target, "react_iqr >= Q75")])
        for base in "AC":
            compare(paired_summary(group, "_" + base), bases.loc[(target, f"within_{base}_only")])
        print(
            f"DMS in {target}, {summary['wins_zd_gt_e']:,}/{len(group):,} improved, "
            f"mean gain {summary['diff_zd_e']:+.3f}, "
            f"95% CI [{summary['ci_zd_e_lo']:+.3f}, {summary['ci_zd_e_hi']:+.3f}]"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequences", type=Path, required=True, help="TSV with transcript, sequence"
    )
    parser.add_argument(
        "--sites", type=Path, required=True, help="TSV with target, transcript, end, reactivity, e"
    )
    parser.add_argument("--out", type=Path, required=True, help="Output transcript table")
    args = parser.parse_args()
    sequences = (
        pd.read_table(args.sequences, dtype={"transcript": str})
        .set_index("transcript", verify_integrity=True)
        .sequence
    )
    sites = pd.read_table(args.sites, dtype={"transcript": str}, float_precision="round_trip")
    rows = rescore(sequences, sites)
    rows.to_csv(args.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
