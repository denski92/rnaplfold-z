# RNAplfold-Z

RNAplfold-Z estimates how hard an RNA interval is to open relative to a
dinucleotide-shuffled background. One RNAplfold run supplies opening energies for
all requested lengths. Five trained NumPy networks estimate the background mean
and standard deviation at each position.

This repository contains the RNAplfold-Z scorer and weights, an example transcript,
regression tests, benchmark data and scripts for the four ISMB manuscript figures.
The [reproduction guide](docs/reproducibility.md) explains what each workflow
computes and which measurements it reads from the study.

## Score a transcript

From the repository root, install the package in a Python 3.10+ environment.
The first example uses a saved RNAplfold run, so NumPy is the only runtime
dependency.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
rnaplfold-z --fasta examples/ftl.fa --openen examples/ftl_openen -u 1,5,30 --out ftl.tsv
```

Compare your `ftl.tsv` with the [complete FTL example output](examples/ftl_scores.tsv).
It contains 2,613 rows, one for each of the 871 endpoints at each requested
length. For a quick check, look for `u=30` and `end=40`. That interval has
`z=3.59` and `flags=0`. The last decimal places can vary slightly across systems.

To generate the energies yourself, install ViennaRNA separately and make sure
its `RNAplfold` executable is on `PATH`. The following command folds the same
RNA once for all three lengths. It was tested with ViennaRNA 2.7.2.

```sh
RNAplfold --version
rnaplfold-z --fasta examples/ftl.fa -W 300 -L 150 -u 1,5,30 --out ftl.tsv
```

Use one full transcript per FASTA file. Case is ignored and T is converted to U.
Ambiguous bases and multiple records are rejected. Keep the sequence around
the interval intact because both the fold and the background depend on it.
The defaults are window width `W=300`, maximum pair span `L=150` and interval
length `u=30`. Omit `--out` to write the table to standard output.

For the human *FTL* transcript ENST00000331825.11, 842 intervals of length 30
fit into 871 bases. Two of the rows illustrate how the local background changes
the interpretation of the energy.

| Interval (1-based, inclusive) | end | u | e | mu | sd | z |
|---|---:|---:|---:|---:|---:|---:|
| 11–40, overlaps the iron-responsive element | 40 | 30 | 0.683 | 0.387 | 0.083 | +3.59 |
| 660–689, GC-rich coding region | 689 | 30 | 0.890 | 0.772 | 0.112 | +1.05 |

### Reuse an existing fold

Pass `--openen path/to/query_openen` to skip folding. Use the total opening
energies from `RNAplfold -O` for the **same sequence, W, L and 37 °C settings**,
with columns through at least the largest requested `u`. The reader checks the
positions and lengths and divides each column by `u`. The file alone cannot
verify the sequence identity or folding settings. A probability table such as
`*_lunp` is incompatible.

### Read the scores

Each TSV row describes the interval `[end - u + 1, end]`. Blank cells indicate
unavailable values, including the first `u - 1` endpoints for each length.

- `e` is the observed opening energy per nucleotide. `mu` and `sd` are the
  predicted null mean and standard deviation in the same units, kcal mol⁻¹ nt⁻¹.
  Multiply each by `u` for whole-interval units.
- `z = (e - mu) / sd`. Positive values mean harder to open than expected.
  Negative values mean more accessible. A z-score does not give a tail probability.
  The scorer clips negative energy rounding noise to zero when computing `z`.
- `flank_nt` counts the bases outside the target in the union of covering
  windows. `context_nt` counts the additional bases used outside this span,
  up to 500 on either side.
- `flags` is a bit mask. Zero means no warnings. For a conservative analysis,
  keep zero. To allow short surroundings while excluding the other warnings,
  keep rows with `(flags & 31) == 0` and report bits 32 and 64 separately.

| Bit value | Meaning |
|---:|---|
| 1 | No complete interval at this endpoint |
| 2 | Expected window GC fraction outside 0.05–0.95 |
| 4 | Sequence shorter than `2W` |
| 8 | Missing or nonfinite energy |
| 16 | Outside `50 ≤ W ≤ 500`, `50 ≤ L ≤ min(W, 400)` or `1 ≤ u ≤ 50` |
| 32 | Fewer than 100 flank and context bases combined |
| 64 | 100–249 flank and context bases combined |

### Python API

```python
import rnaplfold_z

model = rnaplfold_z.Model()  # Load once and reuse for other transcripts.
seq = rnaplfold_z.read_fasta("examples/ftl.fa")
energies = rnaplfold_z.read_openen("examples/ftl_openen", us=[30], n=len(seq))
rows = model.score(seq, energies, W=300, L=150)[30]
print(f"{rows['z'][40 - 1]:+.2f}")  # +3.59
```

For a new fold, use `energies = rnaplfold_z.fold(seq, W=300, L=150, us=[30])`.
`score` expects a mapping from each `u` to one **per-nucleotide** energy per
sequence position. Index `end - 1` selects the endpoint. The API also returns
the expected window GC fraction as `gc_w`. See the [feature calculations](src/rnaplfold_z/features.py)
and [ensemble](src/rnaplfold_z/model.py) for the numerical details.

## Reproduce the paper

Use Python 3.11–3.14 with the pinned analysis dependencies. Run these commands
from the repository root. The tests that require RNAplfold skip automatically
when the executable is absent.

```sh
python -m pip install -c requirements-paper.txt ".[paper,test]"
python -m pytest -q
python -m benchmarks.verify
python -m figures
```

For a fresh *FTL* fold, run `python -m benchmarks.verify --refold`. For fresh
CPU timings and direct shuffles see [the benchmark commands](docs/reproducibility.md#measure-cpu-time).
The wheel includes the scorer and all five members. Keep the source checkout
for the example, benchmarks, figure scripts and reference data.

| Figure | Source | Output under `results/figures/` |
|---|---|---|
| 1. Method and training design | [method.py](figures/method.py) | `fig1_method.pdf` |
| 2. Precision and calibration | [precision.py](figures/precision.py) | `fig2_precision.pdf` |
| 3. CPU scaling | [scaling.py](figures/scaling.py) | `fig3_scaling.pdf` |
| 4. FTL, DMS-seq and tRNA tiles | [examples.py](figures/examples.py) | `fig4_examples.pdf` |

## Citation and license

Denis Skibinski. *RNAplfold-Z: single-run dinucleotide z-scores for local RNA
accessibility at transcriptome and genome level*. See [CITATION.cff](CITATION.cff)
for software attribution. The code and trained weights are released under the
[MIT license](LICENSE).
