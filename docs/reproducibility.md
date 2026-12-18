# Reproducing the ISMB results

Start with the [installation instructions](../README.md#reproduce-the-paper).
Run all commands from the repository root. Once the dependencies are installed,
the checks and plots work offline.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -q -rs
python -m benchmarks.verify
python -m figures
```

`benchmarks.verify` compares the recomputed numbers with the study results.
A failed comparison exits with an error. Add `--refold` to run RNAplfold on
the example transcript. The default uses the saved opening energies.

## Which results can I reproduce?

| Panel | Input from the study | Calculation in this repository |
|---|---|---|
| 1A–B | Window geometry and training design | Draw the schematic with vector paths and text |
| 2A,D | Site features, observed energies and 1,000 draws per site | Run the networks, reconstruct reference scores and compare errors by group |
| 2B | 6,000 draws for each of 420 interior sites | Repeat 50 random half-splits and find the crossing of the two error curves |
| 2C | Counts, sums of z and sums of squared z by stratum | Pool moments over all 26 folding settings and calculate mean and SD |
| 3A–B | Single-core measurements, length histograms and 5,774 chunk records | Recalculate CPU projections and measured scan totals |
| 4A | *FTL* sequence, trace and 5,000 direct draws | Recompute the trace and check five direct z-scores |
| 4B | Per-transcript correlations and published group summaries | Recompute group means, improvement counts and paired intervals |
| 4C | Genome-wide tile counts and enrichment tables | Check reported AUROCs, denominators and top-ranked hit counts |

The plotting scripts use the saved study values so the published coordinates and
rounding stay fixed. The benchmark scripts test those inputs independently where
the relevant records are available. Model training, processing the raw DMS-seq
reads and generating the full chromosome scan are outside this checkout.

## Check the scorer

The [weights](../src/rnaplfold_z/weights/) directory contains the five original
RNAplfold-Z networks and their normalization metadata from 14 November 2026.
The `pipeline_version` field in each JSON file identifies the training pipeline.
The Python package has its own release version.

Each network takes the same ordered 44 features and has three hidden layers of 128 SiLU units.
To combine the predictions, average the means and the second moments
`sd² + mu²`, then subtract the square of the mixture mean. The minimum mixture
SD is 0.06 times the training SD for that interval length.

The regression fixture [reference.npz](../tests/data/reference.npz) contains
sequences, settings, input energies and arrays produced by the original CPU
implementation. It covers *FTL*, short and compositionally extreme sequences,
missing energies, invalid endpoints and multiple window sizes. Tests compare
flags and geometry exactly. Floating-point comparisons allow for variation
in float32 matrix multiplication across CPUs and BLAS implementations.

During the rewrite, identical inputs to the two CPU implementations gave
identical arrays across 137,460 synthetic intervals. The two command lines
also produced byte-identical TSV output for the 871-base *FTL* example at
`u=1,5,30` with the same fold. The historical benchmark tables were produced
in separate runs. Their maximum absolute difference in z on replay was under
0.000002. The test limit is 0.00001.

## Precision and calibration

Run `python -m benchmarks.precision` for Figure 2 alone. Files under
[precision](../benchmarks/data/precision/) have the following conventions.

- `kilo.tsv.gz` contains 540 human and 510 non-human sites at `W=300, L=150,
  u=30`. `broad.tsv.gz` contains 7,980 sites at 13 settings, with reference
  moments from 300 draws. Each `*_features.npz` matrix follows its TSV row
  order. The matrices are the original 44 inputs before standardization.
  This permits inference without redistributing the underlying transcriptomes.
  Ten rows across the two tables come from one ambiguous sequence. The
  stored inputs preserve those rows. The scorer accepts unambiguous RNA only.
- `draws.npz` stores the per-nucleotide energies as integers in millionths
  to retain the original six decimal places. `first` follows the 1,050-row
  table. `extra` holds the next 5,000 draws per human interior site, sorted
  by `job_unit`. `refold` contains the observed energies used for these sites.
  Direct z-scores use the sample SD with denominator `K - 1`.
- For each split, the first 3,000 draws of a seeded permutation form the
  reference. Increasing prefixes of the other half give the direct estimates.
  The script averages the 50 median absolute errors at each draw count and
  interpolates in log-log space. Seed 20261121 gives a crossing near 1,605.
  The human 1,000-draw comparison gives Pearson `r = 0.9984` and median
  absolute error 0.034.
- `ends.tsv` and `strata.tsv` summarize held-out Markov RNAs. The respective
  observation counts are 5,188,030 and 15,599,995. These plots use population
  SD. The two counts refer to different groupings of the test set.

## Measure CPU time

For a short local run on Unix, make `RNAplfold` available on `PATH` and use
one thread for BLAS and OpenMP. The command writes tab-separated timings to
standard output and compares newly drawn *FTL* energies with the archived values.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.time_cpu --lengths 600 2000 --sites 3 --draws 3 --ftl
```

For the grid through 1 Mb and 1,000 draws per site, use the following longer
run. Budget at least an hour of CPU time, depending on the machine.

```sh
mkdir -p results
python -m benchmarks.time_cpu --paper-lengths --sites 10 --draws 1000 --ftl > results/timing.tsv
```

The timing script measures each requested setting once. `fold_cpu_s` measures
the child processes and `python_cpu_s` includes file handling and scoring.
Direct-shuffle rows on the 2-kb RNA are cumulative. At 1 Mb the script uses
250-kb pieces with 820 nt of padding at each available boundary. The five
*FTL* checks use seeds `20261121 + end`. The [direct sampler](../benchmarks/shuffle.py)
preserves the target's nucleotide counts and the pooled flanks' cyclic
dinucleotide counts. Its 200-pseudocount prior is in [prior.json](../benchmarks/data/prior.json).

Figure 3 uses the study's [timing tables](../benchmarks/data/scaling/), measured
on a single pinned Intel Core Ultra 7 265K core with ViennaRNA 2.7.2. Repeat counts
are in `n_reps`. New timings depend on CPU, software and load. The projections
use transcript lengths for the model and local fragment lengths for direct
refolding. The MANE Select distribution covers 19,363 transcripts and
71,545,627 nt. At `u=30` the projected model time is 10.2 CPU-h for MANE
Select and 829 CPU-h for both strands of chromosomes 1–22.

The separate three-length cluster measurement sums folding CPU and Python CPU
across the 5,774 unique [chunk records](../benchmarks/data/genome/cost_per_chunk.tsv.gz).
Scoring is already included in Python CPU. The sum is 2,385.5 CPU-h and scoring
amounts to 7.5% of folding CPU. The historical scheduler snapshot in
`cost_summary.json` includes retries. The chunk records determine these totals.

## Check the biological examples

**FTL.** The 842 valid intervals in Figure 4A were originally folded with
the ViennaRNA Python bindings. The command-line table and stored trace have
different rounding. `benchmarks.verify --refold` allows 0.00003 in z across
the trace. The five direct estimates use 1,000 draws each at ends 40, 384,
496, 630 and 689. The live test independently generates the first three draws
for each end.

**DMS-seq.** [dms_transcripts.tsv.gz](../benchmarks/data/examples/dms_transcripts.tsv.gz)
contains one row per eligible transcript and condition. The rows were
recalculated with the new scorer from prepared K562 reactivities and cached
opening energies. The study's original summary tables used unrounded energies
from the ViennaRNA bindings. The verification allows 0.000001 for correlations
and interval bounds and requires exact counts.

For each transcript, `re` and `rzd` are Spearman correlations of reactivity
with `-e` and `-z`. The A and C suffixes restrict the analysis to one base.
The code requires at least 20 informative pooled sites or 10 within a base,
variable reactivity and a transcript length of at least `2W`. The high-IQR
group uses the upper quartile of the transcript reactivity interquartile
ranges. Resampling paired transcript correlations 1,000 times with seed
20261116 gives the following differences.

| Condition | Transcripts | Better with −z | Mean difference | 95% bootstrap interval |
|---|---:|---:|---:|---:|
| In vitro | 1,055 | 1,010 | +0.056 | +0.053 to +0.058 |
| In vivo | 1,271 | 1,034 | +0.032 | +0.030 to +0.035 |

To repeat the scoring step with separately prepared inputs, use the following
command. The two large input tables are omitted from this repository.

```sh
python -m benchmarks.dms --sequences sequences.tsv --sites sites.tsv --out transcripts.tsv
```

- `sequences.tsv` has one `transcript` identifier and full `sequence` per row.
- `sites.tsv` has `target`, `transcript`, `end`, `reactivity` and `e`. Each row
  represents one measured A or C with a one-based endpoint and a normalized,
  control-subtracted reactivity. Supply single-nucleotide opening energies
  at `W=L=400` for `vitro` and `W=L=300` for `vivo`. Include each endpoint
  once per transcript and condition. The bundled replay covers 1,251,874
  sites in vitro and 1,265,357 in vivo.

**Genome scan.** [Genome tables](../benchmarks/data/genome/) cover both strands
of GRCh38 chromosomes 1–22. The scan used 100-nt tiles at a 50-nt step with at
least 80 scored intervals at `u=5`. Excluding repeats left 52,847,569 tiles,
214 of which overlapped a same-strand Rfam tRNA. Figure 4C uses the
`nonrepeat` stratum. The mean z-score has AUROC 0.672 and retrieves 10 of the
214 positives in the highest 1%. The repository includes summary statistics
and the antisense comparison. Independent reranking would require the original
tile-level scores.

## Compare the figures

Each plot is drawn from code and study tables. The [four ISMB PDFs](../figures/reference/)
are read only for validation. For a single figure or a different destination, use
`python -m figures --only 2 --out results/preview`. For comparisons install
Poppler's `pdftotext` and `pdftoppm` utilities.

```sh
python -m figures --check-labels
python -m figures --check-pixels
```

The first command matches every word and number to its reference location
within two PDF points in each direction. The second compares the complete
rendered pages at 216 dpi. All four passed the pixel comparison with Matplotlib
3.10.8 and FreeType 2.14.3 in the original environment. A pip installation
of the same Matplotlib version using FreeType 2.6.1 produced small glyph shifts
and passed the 577 label comparisons. To inspect your build, run
`python -c "from matplotlib import ft2font; print(ft2font.__freetype_version__)"`.

## Data sources

The ISMB manuscript identifies GENCODE v46 and vM25, MANE Select v1.5, Ensembl,
Ensembl Genomes and NCBI RefSeq as sequence and annotation sources. The
example is human *FTL* ENST00000331825.11. The K562 DMS-seq analysis uses
GEO accession GSE45803. The autosomal scan uses GRCh38, Rfam 15.1 and the
UCSC hg38 RepeatMasker track (`rmsk`, retrieved 5 October 2026).
Consult the manuscript for study design and the individual data citations.
