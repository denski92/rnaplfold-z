"""Small direct-shuffle checks use the same seeds as the FTL validation."""

import random
import shutil
from collections import Counter

import numpy as np
import pytest

from benchmarks import DATA, ROOT
from benchmarks.shuffle import Site
from rnaplfold_z import read_fasta


def cyclic_pairs(seq):
    return Counter(zip(seq, seq[1:] + seq[:1]))


@pytest.mark.parametrize(
    "u,b", [(30, 30), (30, 40), (30, 434), (30, 871), (1, 1), (1, 871), (50, 50)]
)
def test_composition_and_cyclic_steps(u, b):
    seq = read_fasta(ROOT / "examples/ftl.fa")
    site = Site(seq, b, W=50 if u == 50 else 300, u=u)
    rng = random.Random(20261121 + b)
    for _ in range(3):
        draw = site.draw(rng)
        end = site.local_end
        assert draw.startswith(site.before)
        assert draw.endswith(site.after)
        assert Counter(draw[end - u : end]) == Counter(site.target)
        right = draw[end : end + len(site.right)]
        left = draw[len(site.before) : end - u]
        assert cyclic_pairs(right + left) == cyclic_pairs(site.right + site.left)


@pytest.mark.skipif(shutil.which("RNAplfold") is None, reason="Requires ViennaRNA")
def test_first_three_draws_at_all_five_sites():
    seq = read_fasta(ROOT / "examples/ftl.fa")
    with np.load(DATA / "examples/ftl_draws.npz") as reference:
        for b in (40, 384, 496, 630, 689):
            result = Site(seq, b).refold(draws=3, seed=20261121 + b)
            np.testing.assert_allclose(result, reference[str(b)][:3], rtol=0, atol=5.1e-6)
