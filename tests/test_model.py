"""Numerical parity against the previous CPU implementation and independent edge cases."""

from pathlib import Path

import numpy as np
import pytest

from rnaplfold_z import Flag, Model, read_fasta
from rnaplfold_z.features import FEATURES, SequenceCounts

REFERENCE = Path(__file__).parent / "data/reference.npz"
with np.load(REFERENCE) as data:
    CASES = [name.removesuffix("_settings") for name in data.files if name.endswith("_settings")]


@pytest.fixture(scope="module")
def model():
    return Model()


@pytest.mark.parametrize("case", CASES)
def test_original_scorer(model, case):
    # The reference was recorded before the rewrite. Do not generate it with
    # the code being tested. Float32 matrix products vary slightly across CPUs.
    with np.load(REFERENCE) as ref:
        sequence = ref[case + "_seq"].item()
        W, L, u = map(int, ref[case + "_settings"])
        energy = ref[case + "_input"]
        result = model.score(sequence, {u: energy}, W=W, L=L)[u]
        for field in ("e", "flags", "flank_nt", "context_nt", "gc_w"):
            np.testing.assert_array_equal(result[field], ref[f"{case}_{field}"])
        for field in ("mu", "sd", "z"):
            atol = 2e-5 if field == "z" else 2e-6
            np.testing.assert_allclose(result[field], ref[f"{case}_{field}"], rtol=0, atol=atol)


def test_one_base_and_no_flank(model):
    out = model.score("U", {1: [0], 2: [0]}, W=50, L=50)
    assert (
        out[1]["flags"][0]
        == Flag.SHORT_SEQUENCE | Flag.GC_OUTSIDE_TRAINING | Flag.SHORT_SURROUNDINGS
    )
    assert out[2]["flags"][0] == Flag.NO_INTERVAL
    assert np.isnan(out[2]["mu"][0])


def test_context_does_not_count_junctions():
    # At end 800 the 30-nt target has 270 nt on each side inside the span.
    # The two 500-nt segments outside it each contribute 499 steps.
    seq = "A" * 500 + "C" * 570 + "G" * 500
    batch = SequenceCounts(seq).batch(300, 150, 30, np.array([800]))
    row = dict(zip(FEATURES, batch.inputs[0]))
    assert batch.flank_nt[0] == 540
    assert batch.context_nt[0] == 1000
    assert row["cf_AA"] == row["cf_GG"] == 0.5
    assert row["cf_AG"] == row["cf_AC"] == row["cf_CG"] == 0
    assert row["ctx_w"] == pytest.approx(998 / 1198)
    assert row["f_CC"] == 1


def test_batching_does_not_create_new_ends(model, monkeypatch):
    seq = read_fasta(Path(__file__).resolve().parents[1] / "examples/ftl.fa")
    e = {30: np.linspace(0, 1, len(seq))}
    full = model.score(seq, e, 300, 150)[30]
    monkeypatch.setattr("rnaplfold_z.model.BATCH_SIZE", 83)
    split = model.score(seq, e, 300, 150)[30]
    for key in full:
        np.testing.assert_allclose(split[key], full[key], atol=1e-5, rtol=0)


def test_missing_energy_and_dna(model):
    seq = "acgt" * 150
    e = np.ones(len(seq))
    e[75] = np.nan
    r = model.score(seq, {5: e}, W=300, L=150)[5]
    assert np.all(r["flags"][:4] == Flag.NO_INTERVAL)
    assert r["flags"][75] == Flag.MISSING_ENERGY
    assert np.isnan(r["z"][75]) and np.isfinite(r["mu"][75])
    assert np.all(r["flags"][76:] == 0)


@pytest.mark.parametrize(
    "seq,energy", [("ACN", {1: [0] * 3}), ("", {1: []}), ("AC", {1: [0]}), ("UG", {0: [1, 1]})]
)
def test_bad_inputs(model, seq, energy):
    with pytest.raises(ValueError):
        model.score(seq, energy, 50, 50)
