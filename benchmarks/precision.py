"""Replay the two accuracy panels and the disjoint half-splits of Figure 2."""

import json

import numpy as np
import pandas as pd

from rnaplfold_z import Model

from . import DATA

PRECISION = DATA / "precision"
GRID = (10, 20, 30, 50, 100, 200, 300, 500, 750, 1000, 1300, 1500, 2000, 2500, 3000)


def load_sites(name):
    """The first 1,000 draws and stored features use this exact row order."""
    return pd.read_table(PRECISION / f"{name}.tsv.gz", float_precision="round_trip")


def replay_model(model, name):
    """Predict from the 44 archived features, then compare to the original run."""
    sites = load_sites(name)
    with np.load(PRECISION / f"{name}_features.npz") as archive:
        x = archive["features"]
    mu, sd = model.predict(x, sites.u.to_numpy())
    z = (sites.e.to_numpy() - mu) / sd
    # CPU BLAS kernels and batch sizes affect the last float32 digits.
    np.testing.assert_allclose(mu, sites.model_mu, atol=2e-6, rtol=0)
    np.testing.assert_allclose(sd, sites.model_sd, atol=2e-6, rtol=0)
    np.testing.assert_allclose(z, sites.model_z, atol=1e-5, rtol=0)
    maximum = float(np.max(np.abs(z - sites.model_z)))
    print(f"{len(sites):,} {name} rows, max absolute change in z = {maximum:.3g}")
    return sites.assign(model_z=z, model_sd=sd, model_mu=mu)


def empirical_z(energy, draws):
    """Use sample SD within a site, as in the direct-shuffle reference."""
    return (energy - draws.mean(axis=1)) / draws.std(axis=1, ddof=1)


def half_splits(sites):
    """Reconstruct the error curve using the archived 6,000 draws per interior site."""
    with np.load(PRECISION / "draws.npz") as archive:
        # Draws were originally saved to six decimal places. Integer storage
        # preserves every digit and avoids shipping thousands of JSON files.
        first = archive["first"] / 1e6
        extra = archive["extra"] / 1e6
        energy = archive["refold"]
    np.testing.assert_allclose(empirical_z(sites.e.to_numpy(), first), sites.ref_z, atol=1e-12)

    # The extra five batches are sorted by job number. The first is in table order.
    interior = sites[(sites["set"] == "human_panels") & (sites.zone == "interior")]
    interior = interior.sort_values("job_unit")
    np.testing.assert_allclose(energy, interior.e, atol=1e-5, rtol=0)
    draws = np.column_stack((first[interior.index], extra))
    np.testing.assert_equal(draws.shape, (420, 6000))
    model_z = (energy - interior.model_mu.to_numpy()) / interior.model_sd.to_numpy()
    rng = np.random.default_rng(20261121)
    errors = []
    for _ in range(50):
        # Each site has its own independent permutation. The two halves never
        # overlap. Nested prefixes of the second half give the k-draw estimates.
        order = np.argsort(rng.random(draws.shape), axis=1)
        shuffled = np.take_along_axis(draws, order, axis=1)
        reference = empirical_z(energy, shuffled[:, :3000])
        pool = shuffled[:, 3000:]
        row = [np.median(np.abs(model_z - reference))]
        for k in GRID:
            direct = empirical_z(energy, pool[:, :k])
            row.append(np.median(np.abs(direct - reference)))
        errors.append(row)

    # Average the 50 per-split medians before log-log interpolation.
    curve = np.mean(errors, axis=0)
    archived = pd.read_table(PRECISION / "curve_ext6k.tsv")
    np.testing.assert_array_equal(archived.k, [0, *GRID])
    np.testing.assert_allclose(curve[1:], archived.median_abs_err_z[1:], atol=1e-12, rtol=0)
    np.testing.assert_allclose(curve[0], archived.median_abs_err_z.iloc[0], atol=1e-6, rtol=0)
    log_errors = np.log(np.minimum.accumulate(curve[1:]))
    if not log_errors[-1] <= np.log(curve[0]) <= log_errors[0]:
        raise ValueError("No crossing in the measured shuffle range")
    crossing = np.exp(np.interp(np.log(curve[0]), log_errors[::-1], np.log(GRID[::-1])))
    return curve[0], dict(zip(GRID, curve[1:])), crossing


def calibration():
    """Pool sufficient statistics over settings before computing population SD."""

    def aggregate(name, by):
        data = pd.read_table(PRECISION / f"{name}.tsv")
        np.testing.assert_equal(len(data[["W", "L"]].drop_duplicates()), 26)
        rows = data.groupby(by)[["n", "z", "z2"]].sum().reset_index()
        rows["mz"] = rows.z / rows.n
        rows["sd"] = np.sqrt(rows.z2 / rows.n - rows.mz**2)
        return rows

    return aggregate("ends", ["end", "obin"]), aggregate("strata", ["gc"])


def verify():
    model = Model()
    sites = replay_model(model, "kilo")
    broad = replay_model(model, "broad")
    np.testing.assert_equal(len(broad[["W", "L", "u"]].drop_duplicates()), 13)
    np.testing.assert_allclose(empirical_from_moments(broad), broad.ref_z, atol=1e-10)
    human = sites[sites["set"] == "human_panels"]
    other = sites[sites["set"] == "nonhuman"]
    np.testing.assert_array_equal(other.groupby("org").size().values, np.full(17, 30))

    def metrics(rows):
        r = rows.model_z.corr(rows.ref_z)
        error = (rows.model_z - rows.ref_z).abs()
        return r, error.median()

    groups = [
        ("Human", human, 540, 0.9984, 0.034),
        ("Interior", human[human.zone == "interior"], 420, 0.9987, 0.033),
        ("5' end", human[human.zone == "end5"], 60, 0.9983, 0.048),
        ("3' end", human[human.zone == "end3"], 60, 0.9974, 0.042),
        ("Non-human", other, 510, 0.9983, 0.034),
    ]
    for label, rows, n, expected_r, expected_error in groups:
        r, error = metrics(rows)
        np.testing.assert_equal(
            (len(rows), round(r, 4), round(error, 3)), (n, expected_r, expected_error)
        )
        print(f"{label:<12} n={n:3}   r={r:.4f}   median |Δz|={error:.3f}")

    group_r, group_error = np.median([metrics(g) for _, g in other.groupby("org")], axis=0)
    np.testing.assert_equal((round(group_r, 4), round(group_error, 3)), (0.9985, 0.035))
    np.testing.assert_equal(round((human.model_sd / human.ref_sd).median(), 3), 1.004)
    np.testing.assert_equal(round((human.model_z - human.ref_z).abs().quantile(0.9), 3), 0.087)
    np.testing.assert_equal((len(broad), round(metrics(broad)[1], 3)), (7980, 0.050))
    ends, gc = calibration()
    np.testing.assert_equal((ends.n.sum(), gc.n.sum()), (5188030, 15599995))
    print(
        f"Markov calibration, {ends.n.sum():,.0f} boundary and {gc.n.sum():,.0f} GC-bin observations"
    )
    np.testing.assert_array_equal(
        np.round([ends.mz.min(), ends.mz.max(), ends.sd.min(), ends.sd.max()], 3),
        [-0.010, 0.013, 0.990, 1.011],
    )
    np.testing.assert_array_less(gc.mz.abs().max(), 0.004)
    np.testing.assert_array_equal(np.round([gc.sd.min(), gc.sd.max()], 3), [0.990, 1.000])
    median, curve, crossing = half_splits(sites)
    plotted = json.loads((PRECISION / "summary_ext6k.json").read_text())
    np.testing.assert_array_equal(plotted["curve"], [[k, round(e, 5)] for k, e in curve.items()])
    np.testing.assert_equal(round(median, 5), plotted["model_median_abs_err_z_vs_ref3000"])
    np.testing.assert_allclose(crossing, plotted["kstar_median_curve_exact"], atol=0.1, rtol=0)
    np.testing.assert_equal(
        (round(median, 3), round(curve[300], 4), round(curve[1000], 3), round(crossing)),
        (0.025, 0.0473, 0.029, 1605),
    )
    print(f"50 half-splits, median model error {median:.5f}, equivalent shuffles {crossing:,.1f}")


def empirical_from_moments(sites):
    return (sites.e - sites.ref_mean) / sites.ref_sd


if __name__ == "__main__":
    verify()
