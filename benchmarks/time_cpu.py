"""Measure RNAplfold-Z and direct shuffling on this computer (Unix)."""

import argparse
import csv
import resource
import sys
import time

import numpy as np

from rnaplfold_z import Model, fold, read_fasta

from . import ROOT
from .shuffle import BASES, Site, balanced_steps

SITES = (1000, 500, 600, 700, 800, 900, 1100, 1200, 1300, 1400)
LENGTHS = (600, 1000, 2000, 5000, 10000, 50000, 250000, 1000000)


def markov_rna(n):
    """Same 50% target GC composition, prior and seeds as the timing study."""
    pi = np.full(4, 0.25)
    steps, _ = balanced_steps(pi)
    cdf = np.cumsum(steps / steps.sum(axis=1, keepdims=True), axis=1)
    cdf[:, -1] = 1.0
    rng = np.random.default_rng(20261214 + n)
    codes = np.empty(n, dtype=np.int8)
    codes[0] = rng.choice(4, p=pi)
    draws = rng.random(n)
    for i in range(1, n):
        codes[i] = (draws[i] > cdf[codes[i - 1]]).sum()
    return np.frombuffer(BASES.encode(), dtype=np.uint8)[codes].tobytes().decode()


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def time_length(model, seq, us, W=300, L=150):
    """Measure child CPU and Python CPU separately, including the energy read."""
    n = len(seq)
    # At 1 Mb the plotted measurement used 250 kb pieces with W + 520 nt
    # of padding at artificial boundaries. Discard padding in the site count.
    size = 250_000 if n >= 1_000_000 else n
    halo = W + 520
    fold_start, python_start = child_cpu(), time.process_time()
    count = 0
    for start in range(0, n, size):
        stop = min(start + size, n)
        lo, hi = max(0, start - halo), min(n, stop + halo)
        piece = seq[lo:hi]
        energies = fold(piece, W, L, us)
        scores = model.score(piece, energies, W, L)
        count += sum(np.isfinite(row["z"][start - lo : stop - lo]).sum() for row in scores.values())
    return count, child_cpu() - fold_start, time.process_time() - python_start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=[600],
        help="Synthetic lengths in nt (default 600)",
    )
    parser.add_argument(
        "--paper-lengths", action="store_true", help="Run the full length grid through 1 Mb"
    )
    parser.add_argument(
        "--sites",
        type=int,
        default=0,
        choices=range(11),
        help="Time the first N direct-shuffle sites on the 2 kb RNA",
    )
    parser.add_argument("--draws", type=int, default=3, help="Draws per site, paper used 1000")
    parser.add_argument(
        "--ftl", action="store_true", help="Also refold direct draws at the five FTL sites"
    )
    args = parser.parse_args()
    if args.draws < 1 or min(args.lengths) < 300:
        parser.error("Use positive draw counts and lengths >= 300")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "sequence",
            "nt",
            "u",
            "sites",
            "draws_per_site",
            "fold_cpu_s",
            "python_cpu_s",
            "total_cpu_s",
        ]
    )
    model = Model()
    for n in LENGTHS if args.paper_lengths else args.lengths:
        seq = markov_rna(n)
        for us in ([30], [1, 5, 30]):
            count, folding, scoring = time_length(model, seq, us)
            writer.writerow(
                ["Markov", n, ",".join(map(str, us)), count, 0, folding, scoring, folding + scoring]
            )
            sys.stdout.flush()
    if args.sites:
        seq = markov_rna(2000)
        start, python_start = child_cpu(), time.process_time()
        for i, b in enumerate(SITES[: args.sites], 1):
            Site(seq, b).refold(args.draws, 20261214 + 90000 + b)
            folding = child_cpu() - start
            python = time.process_time() - python_start
            writer.writerow(
                ["Markov cumulative", 2000, 30, i, args.draws, folding, python, folding + python]
            )
            sys.stdout.flush()
    if args.ftl:
        seq = read_fasta(ROOT / "examples/ftl.fa")
        with np.load(ROOT / "benchmarks/data/examples/ftl_draws.npz") as archive:
            for endpoint in archive.files:
                b = int(endpoint)
                start, python_start = child_cpu(), time.process_time()
                values = Site(seq, b).refold(args.draws, 20261121 + b)
                folding, python = child_cpu() - start, time.process_time() - python_start
                saved = archive[endpoint][: args.draws]
                np.testing.assert_allclose(values[: len(saved)], saved, atol=5.1e-6, rtol=0)
                writer.writerow(
                    [f"FTL end {b}", len(seq), 30, 1, args.draws, folding, python, folding + python]
                )


if __name__ == "__main__":
    main()
