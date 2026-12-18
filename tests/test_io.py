"""Exercise the CLI without requiring an installed ViennaRNA binary for every test."""

import csv
import shutil
from pathlib import Path

import numpy as np
import pytest

from rnaplfold_z import read_fasta, read_openen
from rnaplfold_z.cli import main

TABLE = "#opening energies\n #i$\tl=1\t2\t3\t\n1\t0.4\tNA\tNA\n2\t0.5\t1.2\tNA\n3\t0.8\t1.1\t2.1\n"


def test_reuse_file(tmp_path):
    fasta = tmp_path / "test.fa"
    fasta.write_text(">one\nac\nt\n")
    assert read_fasta(fasta) == "ACU"
    path = tmp_path / "scores_openen"
    path.write_text(TABLE)
    energies = read_openen(path, [3, 1], 3)
    np.testing.assert_allclose(energies[3], [np.nan, np.nan, 0.7])
    np.testing.assert_allclose(energies[1], [0.4, 0.5, 0.8])
    dest = tmp_path / "scores.tsv"
    main(["--fasta", str(fasta), "--openen", str(path), "-u", "3,1", "--out", str(dest)])
    with dest.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == 6
    assert rows[0]["flags"] == "1" and rows[0]["z"] == ""
    assert rows[2]["end"] == "3" and rows[2]["e"] == "0.7"
    assert rows[3]["end"] == "1" and rows[3]["u"] == "1"


@pytest.mark.parametrize("bad", ["ACGU\n", ">a\nAC\n>b\nGU\n", ">n\nANN\n", ">empty\n"])
def test_one_record_only(tmp_path, bad):
    path = tmp_path / "input.fa"
    path.write_text(bad)
    with pytest.raises(ValueError):
        read_fasta(path)


@pytest.mark.parametrize(
    "content,lengths,n",
    [
        (TABLE, [4], 3),
        (TABLE, [1], 4),
        (TABLE, [1, 1], 3),
        (TABLE, [0], 3),
        (TABLE.replace("2\t0.5", "3\t0.5"), [1], 3),
        (TABLE.replace("opening energies", "unpaired probabilities"), [1], 3),
    ],
)
def test_bad_table(tmp_path, content, lengths, n):
    path = tmp_path / "input_openen"
    path.write_text(content)
    with pytest.raises(ValueError):
        read_openen(path, lengths, n)


@pytest.mark.parametrize("refold", [False, True], ids=["saved", "live"])
def test_ftl(tmp_path, refold):
    dest = tmp_path / "ftl.tsv"
    fasta = Path(__file__).resolve().parents[1] / "examples/ftl.fa"
    args = ["--fasta", str(fasta), "-u", "1,5,30", "--out", str(dest)]
    if not refold:
        args += ["--openen", str(fasta.with_name("ftl_openen"))]
    elif not shutil.which("RNAplfold"):
        pytest.skip("Requires ViennaRNA")
    main(args)

    expected = np.genfromtxt(fasta.with_name("ftl_scores.tsv"), delimiter="\t", names=True)
    actual = np.genfromtxt(dest, delimiter="\t", names=True)
    assert actual.dtype.names == expected.dtype.names
    assert len(actual) == len(expected) == 3 * 871
    for field in ("end", "u", "flank_nt", "context_nt", "flags"):
        np.testing.assert_array_equal(actual[field], expected[field])
    # The CLI rounds to six significant digits. Allow for small BLAS differences.
    for field in ("e", "mu", "sd", "z"):
        atol = 2e-5 if field == "z" else 2e-6
        np.testing.assert_allclose(actual[field], expected[field], rtol=1e-5, atol=atol)

    rows = actual[(actual["u"] == 30) & (actual["flags"] == 0)]
    assert len(rows) == 842
    z = dict(zip(rows["end"], rows["z"]))
    assert z[40] == pytest.approx(3.59, abs=0.005)
    assert z[689] == pytest.approx(1.05, abs=0.005)
