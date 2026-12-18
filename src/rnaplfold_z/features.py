"""The 44 inputs of RNAplfold-Z, in the order used in training.

All slices here are zero-based and half-open. An interval [a,b] in the
paper is sequence[start:stop] with start = a - 1 and stop = b.
"""

from dataclasses import dataclass

import numpy as np

BASES = "ACGU"
PAIRS = [x + y for x in BASES for y in BASES]
FEATURES = [
    "W",
    "L",
    "inv_sqrt_u",
    "site_fG",
    "site_fC",
    "site_fU",
    "end5_log",
    "end5_frac",
    "end3_log",
    "end3_frac",
    *["f_" + pair for pair in PAIRS],
    "bg_dinuc",
    *["cf_" + pair for pair in PAIRS],
    "ctx_w",
]
CONTEXT_CAP = 500
CONTEXT_PRIOR = 200.0


def clean_sequence(sequence: str) -> str:
    sequence = sequence.strip().upper().replace("T", "U")
    if not sequence or not set(sequence) <= set(BASES):
        raise ValueError("Expected one nonempty sequence containing only A, C, G, U or T")
    return sequence


def _prefix(codes, categories):
    """Row i counts symbols strictly before position i."""
    totals = np.zeros((len(codes) + 1, categories), dtype=np.int32)
    totals[np.arange(1, len(totals)), codes] = 1
    np.cumsum(totals, axis=0, out=totals)
    return totals


def _normalize(counts):
    total = counts.sum(axis=1, keepdims=True)
    return counts / np.where(total > 0, total, 1)


def _flank_frequencies(steps, composition):
    """Preserve the training transform, including the clip for rare pairs.

    Training stored log odds relative to independent bases, clipped at ±3.
    Even when the original counts are available, feeding their raw frequencies
    directly to the network would change predictions at sparse sites.
    """
    expected = (composition[:, :, None] * composition[:, None, :]).reshape(-1, 16)
    eps = 1e-3
    log_odds = np.log((_normalize(steps) + eps) / (expected + eps))
    recovered = np.exp(np.clip(log_odds, -3, 3)) * (expected + eps) - eps
    return _normalize(np.maximum(recovered, 0))


@dataclass
class Batch:
    inputs: np.ndarray
    gc: np.ndarray
    flank_nt: np.ndarray
    context_nt: np.ndarray


class SequenceCounts:
    """Build the nucleotide and step counts once for all requested lengths."""

    def __init__(self, sequence: str):
        lookup = np.zeros(256, dtype=np.uint8)
        lookup[list(b"ACGU")] = np.arange(4)
        self.codes = lookup[np.frombuffer(clean_sequence(sequence).encode(), dtype=np.uint8)]
        self.bases = _prefix(self.codes, 4)
        self.steps = _prefix(4 * self.codes[:-1] + self.codes[1:], 16)

    def _inside(self, start, stop):
        """Count only steps entirely within [start, stop), including empty slices."""
        # Step i joins bases i and i+1. An empty slice at N has no step N.
        first = np.minimum(start, len(self.codes) - 1)
        return self.steps[np.maximum(first, stop - 1)] - self.steps[first]

    def _cycle(self, lo, start, stop, hi):
        """Count steps around the cycle formed by the right and left flanks."""
        counts = self._inside(lo, start) + self._inside(stop, hi)
        left, right = start > lo, hi > stop

        def join(mask, x, y):
            rows = np.flatnonzero(mask)
            pair = 4 * self.codes[x[rows]] + self.codes[y[rows]]
            counts[rows, pair] += 1

        # Join the outer ends, then close the cycle across the target.
        # With one flank, only the wrap from its last to first base is needed.
        join(left & right, hi - 1, lo)
        join(left | right, np.where(left, start - 1, hi - 1), np.where(right, stop, lo))
        return counts

    def batch(self, W: int, L: int, u: int, stop: np.ndarray) -> Batch:
        """Compute features at valid one-based endpoints for one interval length."""
        n = len(self.codes)
        width = min(n, W)
        start = stop - u
        # The union of covering windows is [lo, hi). It shrinks near either end.
        lo = np.maximum(0, stop - width)
        hi = np.minimum(n, start + width)
        left, right = start - lo, hi - stop

        site = self.bases[stop] - self.bases[start]
        flanks = self.bases[hi] - self.bases[lo] - site
        composition = _normalize(flanks)
        # Expected GC of one window after shuffling the pooled flanks.
        window = (site + (width - u) * composition) / width
        gc = window[:, 1] + window[:, 2]
        pooled = self._cycle(lo, start, stop, hi)

        # Context counts exclude steps across the span and its outer junctions.
        before = np.maximum(0, lo - CONTEXT_CAP)
        after = np.minimum(n, hi + CONTEXT_CAP)
        ctx = (self._inside(before, lo) + self._inside(hi, after)).astype(np.float32)
        steps = ctx.sum(axis=1)

        x = np.empty((len(stop), len(FEATURES)), dtype=np.float32)
        x[:, :3] = W, L, np.float32(1) / np.sqrt(np.float32(u))
        x[:, 3:6] = site[:, [2, 1, 3]] / u  # G, C, U. The A fraction is redundant.
        for col, offset in ((6, left), (8, right)):
            distance = offset.astype(np.float32)
            x[:, col] = np.log1p(distance)
            x[:, col + 1] = distance / (W - u) if W > u else 1.0
        x[:, 10:26] = _flank_frequencies(pooled, composition)
        x[:, 26] = 1.0  # Dinucleotide background at inference.
        x[:, 27:43] = ctx / np.maximum(steps[:, None], 1)
        x[:, 43] = steps / (steps + CONTEXT_PRIOR)
        return Batch(x, gc, left + right, (lo - before) + (after - hi))
