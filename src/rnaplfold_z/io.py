"""Read one FASTA and run ViennaRNA or reuse an existing opening-energy file."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .features import clean_sequence
from .model import _positive


def read_fasta(path: str | Path) -> str:
    """Reject multiple records. Concatenating transcripts creates artificial junctions."""
    lines = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    if not lines or not lines[0].startswith(">") or any(s.startswith(">") for s in lines[1:]):
        raise ValueError("Expected exactly one FASTA record starting with '>'")
    return clean_sequence("".join(lines[1:]))


def _lengths(us):
    us = tuple(us)
    for u in us:
        _positive(u, "interval length")
    if not us or len(us) != len(set(us)):
        raise ValueError("Provide at least one length and use each length only once")
    return us


def read_openen(path: str | Path, us, n: int) -> dict[int, np.ndarray]:
    """Convert RNAplfold -O total energies to per-nt energies indexed by end - 1."""
    us = _lengths(us)
    with Path(path).open() as stream:
        if not stream.readline().lower().startswith("#opening energies"):
            raise ValueError("Expected an RNAplfold -O opening-energy file")
        columns = stream.readline().split()[1:]
        if not columns or columns[0] != "l=1" or max(us) > len(columns):
            raise ValueError(f"Opening-energy header lacks the requested length {max(us)}")
        if columns[1:] != [str(i) for i in range(2, len(columns) + 1)]:
            raise ValueError("Expected consecutive interval lengths in the header")

        # RNAplfold writes NA before the first full interval of each length.
        def parse(value):
            return np.nan if value in ("NA", b"NA") else float(value)

        table = np.loadtxt(stream, usecols=(0, *us), converters=parse, ndmin=2)
    if table.shape[0] != n or not np.array_equal(table[:, 0], np.arange(1, n + 1)):
        raise ValueError(f"Expected consecutive positions 1 through {n} in the opening-energy file")
    return {u: table[:, col] / u for col, u in enumerate(us, 1)}


def fold(sequence: str, W: int, L: int, us, executable: str = "RNAplfold"):
    """Fold once for all lengths in an isolated directory and return E/u arrays."""
    sequence = clean_sequence(sequence)
    us = _lengths(us)
    _positive(W, "W")
    _positive(L, "L")
    if L > W or max(us) > min(W, len(sequence)):
        raise ValueError("Require L <= W and u <= min(W, sequence length)")
    command = [executable, "-W", str(W), "-L", str(L), "-u", str(max(us)), "-O"]
    with TemporaryDirectory(prefix="rnaplfold-z-") as work:
        result = subprocess.run(
            command,
            check=False,
            input=f">query\n{sequence}\n",
            text=True,
            cwd=work,
            capture_output=True,
        )
        output = Path(work) / "query_openen"
        if result.returncode or not output.is_file():
            raise RuntimeError(
                f"RNAplfold failed (exit {result.returncode}) {result.stderr.strip()}"
            )
        return read_openen(output, us, len(sequence))
