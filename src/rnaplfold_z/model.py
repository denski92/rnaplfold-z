"""RNAplfold-Z inference with the five trained NumPy networks."""

import json
from enum import IntFlag
from pathlib import Path

import numpy as np

from .features import FEATURES, SequenceCounts

WEIGHTS = Path(__file__).with_name("weights")
BATCH_SIZE = 262_144  # Same matrix shapes as the original CPU scorer.


class Flag(IntFlag):
    NO_INTERVAL = 1
    GC_OUTSIDE_TRAINING = 2
    SHORT_SEQUENCE = 4
    MISSING_ENERGY = 8
    SETTING_OUTSIDE_TRAINING = 16
    SHORT_SURROUNDINGS = 32
    LIMITED_SURROUNDINGS = 64


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class _Network:
    """One member with its own training normalization and two scalar outputs."""

    def __init__(self, path):
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["features"] != FEATURES:
            raise ValueError(f"Unexpected feature order in {path.name}")
        self.center = np.array(meta["x_mean"])
        self.scale = np.array(meta["x_std"])
        self.target = meta["target_scale"]
        self.layers = meta["layers"]
        with np.load(path, allow_pickle=False) as archive:
            self.params = dict(archive)

    def predict(self, inputs, u):
        # Standardize in double precision before the float32 forward pass.
        h = ((inputs - self.center) / self.scale).astype(np.float32)
        for i in range(self.layers):
            name = f"trunk.{2 * i}"
            h = h @ self.params[name + ".weight"].T + self.params[name + ".bias"]
            h = h / (1.0 + np.exp(-h))  # SiLU

        def head(name):
            return (h @ self.params[name + ".weight"].T + self.params[name + ".bias"])[:, 0]

        mean = head("mean")
        logvar = np.clip(head("logvar"), -12, 6)
        # Training standardized the target separately for each length.
        lengths = np.log(self.target["u"])
        log_u = np.log(np.atleast_1d(u).astype(np.float64))
        m = np.interp(log_u, lengths, self.target["m_u"])
        s = np.interp(log_u, lengths, self.target["s_u"])
        return m + s * mean, s * np.exp(0.5 * logvar), s


class Model:
    """The RNAplfold-Z ensemble for scoring RNA opening energies per nucleotide.

    Load the model once and reuse it across sequences.
    """

    def __init__(self):
        self.members = [_Network(WEIGHTS / f"member{i}_multi_s{i}.npz") for i in range(5)]

    def predict(self, inputs: np.ndarray, u) -> tuple[np.ndarray, np.ndarray]:
        """Predict mean and SD for a batch of 44-feature rows and their lengths."""
        if inputs.ndim != 2 or inputs.shape[1] != len(FEATURES):
            raise ValueError("Expected a matrix of 44 inputs per site")
        lengths = np.asarray(u)
        if (
            lengths.shape not in ((), (len(inputs),))
            or not np.issubdtype(lengths.dtype, np.integer)
            or np.any(lengths < 1)
        ):
            raise ValueError("Provide a positive interval length or one length per row")
        # A mixture includes both within-member variance and variation between
        # member means. Averaging the five standard deviations would lose the latter.
        first = np.zeros(len(inputs))
        second = np.zeros(len(inputs))
        for member in self.members:
            mu, sd, target_sd = member.predict(inputs, u)
            first += mu
            second += sd**2 + mu**2
        mean = first / len(self.members)
        variance = second / len(self.members) - mean**2
        # All members use the same target scale. The floor is in physical units.
        return mean, np.maximum(np.sqrt(np.maximum(variance, 1e-12)), 0.06 * target_sd)

    def score(self, sequence: str, energies: dict[int, np.ndarray], W: int, L: int):
        """Score every endpoint. energies[u][b-1] must equal E_u(b)/u.

        The sequence must be the full sequence used for folding. Output arrays
        retain all positions, including the first u-1 unusable endpoints.
        """
        _positive(W, "W")
        _positive(L, "L")
        counts = SequenceCounts(sequence)
        n = len(counts.codes)
        out = {}
        for u, values in energies.items():
            _positive(u, "u")
            energy = np.asarray(values, dtype=float)
            if energy.shape != (n,):
                raise ValueError(f"energies[{u}] must have shape ({n},)")
            keys = ("e", "mu", "sd", "z", "gc_w", "flank_nt", "context_nt")
            row = {key: np.full(n, np.nan) for key in keys}
            row["flags"] = np.full(n, Flag.NO_INTERVAL, dtype=np.uint8)
            out[u] = row
            if u > min(n, W):
                continue
            for first in range(u - 1, n, BATCH_SIZE):
                last = min(first + BATCH_SIZE, n)
                section = slice(first, last)
                batch = counts.batch(W, L, u, np.arange(first + 1, last + 1))
                e = energy[section]
                mu, sd = self.predict(batch.inputs, u)
                # Retain the supplied energy but clamp negative rounding noise
                # at zero for scoring, as in the original implementation.
                z = (np.maximum(e, 0.0) - mu) / sd
                z[~np.isfinite(e)] = np.nan
                for name, value in zip(
                    keys, (e, mu, sd, z, batch.gc, batch.flank_nt, batch.context_nt)
                ):
                    row[name][section] = value
                row["flags"][section] = _flags(batch, e, n, W, L, u)
        return out


def _flags(batch, e, n, W, L, u):
    flags = np.zeros(len(e), dtype=np.uint8)
    if n < 2 * W:
        flags |= int(Flag.SHORT_SEQUENCE)
    if not (50 <= W <= 500 and 50 <= L <= min(W, 400) and u <= 50):
        flags |= int(Flag.SETTING_OUTSIDE_TRAINING)
    flags[(batch.gc < 0.05) | (batch.gc > 0.95)] |= int(Flag.GC_OUTSIDE_TRAINING)
    flags[~np.isfinite(e)] |= int(Flag.MISSING_ENERGY)
    available = batch.flank_nt + batch.context_nt
    flags[available < 100] |= int(Flag.SHORT_SURROUNDINGS)
    flags[(100 <= available) & (available < 250)] |= int(Flag.LIMITED_SURROUNDINGS)
    return flags
