"""Fast checks of the inputs needed by the paper workflows."""

import pytest

pytest.importorskip("pandas")

from benchmarks import verify


def test_scaling():
    verify.check_scaling()


def test_examples():
    verify.check_ftl(refold=False)
    verify.check_summaries()


def test_paired_dms_intervals():
    from benchmarks import dms

    dms.verify()


def test_dms_endpoints_and_ties():
    import numpy as np
    import pandas as pd

    from benchmarks import dms
    from rnaplfold_z import Model

    # End 1 selects the first A. End 4 is U and must be rejected.
    seq = "ACGU" * 150
    ends = np.arange(600).reshape(-1, 4)[:15, :2].ravel() + 1
    e = np.repeat(np.linspace(0.1, 1, 15), 2)
    sites = pd.DataFrame(
        {"target": "vivo", "transcript": "one", "end": ends, "e": e, "reactivity": -e}
    )
    assert dms.rescore({"one": seq}, sites).iloc[0].re == pytest.approx(1)
    sites.loc[0, "end"] = 4
    with pytest.raises(ValueError, match="A or C"):
        dms.transcript(Model(), seq, sites, 300)
