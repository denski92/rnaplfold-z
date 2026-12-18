"""Command line entry point for one transcript."""

import argparse
import sys
from pathlib import Path

import numpy as np

from .io import fold, read_fasta, read_openen
from .model import Model


def write_tsv(stream, scores):
    """Match the paper scorer's column order, six significant digits and empty NA cells."""
    fields = ("e", "mu", "sd", "z", "flank_nt", "context_nt")
    print("end", "u", *fields, "flags", sep="\t", file=stream)
    for u, row in scores.items():
        for end, values in enumerate(zip(*(row[key] for key in fields)), 1):
            cells = ("" if np.isnan(v) else f"{v:.6g}" for v in values)
            print(end, u, *cells, row["flags"][end - 1], sep="\t", file=stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score opening energies along one RNA sequence.")
    parser.add_argument("--fasta", type=Path, required=True, help="Single FASTA record")
    parser.add_argument(
        "--openen", type=Path, help="Reuse RNAplfold -O output for this RNA, W and L"
    )
    parser.add_argument("-W", type=int, default=300, help="Window width (default 300)")
    parser.add_argument("-L", type=int, default=150, help="Maximum pair span (default 150)")
    parser.add_argument("-u", default="30", help="Interval lengths, e.g. 1,5,30 (default 30)")
    parser.add_argument("--out", type=Path, help="Output TSV (default stdout)")
    args = parser.parse_args(argv)
    try:
        us = [int(u) for u in args.u.split(",")]
        seq = read_fasta(args.fasta)
        if args.out and args.out.resolve() in {p.resolve() for p in (args.fasta, args.openen) if p}:
            raise ValueError("Choose an output path distinct from the inputs")
        if args.openen:
            energies = read_openen(args.openen, us, len(seq))
        else:
            energies = fold(seq, args.W, args.L, us)
        scores = Model().score(seq, energies, W=args.W, L=args.L)
        if args.out:
            with args.out.open("w") as stream:
                write_tsv(stream, scores)
        else:
            write_tsv(sys.stdout, scores)
        for u, row in scores.items():
            n = np.count_nonzero(row["flags"] & 0xFE)
            if n:
                print(
                    f"Warning for u={u}, {n} intervals have nonzero quality flags. See README.",
                    file=sys.stderr,
                )
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
