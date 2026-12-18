"""Direct site-specific reference used for the timing and FTL benchmarks.

This is deliberately separate from inference. A single observed interval gets
a new local sequence in every draw and requires a separate RNAplfold result.
"""

import itertools
import json
import math
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rnaplfold_z import read_openen
from rnaplfold_z.features import BASES, CONTEXT_CAP, PAIRS, clean_sequence

from . import DATA


def balanced_steps(pi):
    """Match both margins of the prior step frequencies to the local composition."""
    prior = json.loads((DATA / "prior.json").read_text())
    odds = np.array([prior["rho_bar"][pair] for pair in PAIRS]).reshape(4, 4)
    pi = pi / pi.sum()
    steps = np.outer(pi, pi) * odds
    steps /= steps.sum()
    for _ in range(2000):
        steps *= (pi / steps.sum(axis=1))[:, None]
        steps *= (pi / steps.sum(axis=0))[None, :]
        if all(np.max(abs(steps.sum(axis=i) - pi)) < 1e-13 for i in (0, 1)):
            return steps, prior["alpha"]
    raise RuntimeError("Prior step frequencies did not converge")


def _chain(flank, before, after):
    """Count a cyclic flank and two linear context segments, never a bridge between them."""
    counts = np.zeros((4, 4))
    bases = flank + before + after
    pi = np.array([bases.count(base) + 0.5 for base in BASES])
    prior, alpha = balanced_steps(pi / pi.sum())
    for segment in (flank + flank[:1], before, after):
        for x, y in itertools.pairwise(segment):
            counts[BASES.index(x), BASES.index(y)] += 1
    counts += alpha * prior
    transitions = counts / counts.sum(axis=1, keepdims=True)
    return {x: dict(zip(BASES, map(float, row))) for x, row in zip(BASES, transitions)}


def _permutation(sequence, rng):
    letters = list(sequence)
    rng.shuffle(letters)
    return "".join(letters)


def _last_exits(edges, root, rng):
    """Reserve one exit per non-root vertex so the walk can always get home.

    Loop-erased walks grow a tree directed towards the starting nucleotide.
    Keep the sampling order and retry limit of the original reference.
    """
    for _ in range(100):
        exits = {}
        visited = {root}
        for start in edges:
            if start in visited:
                continue
            path = [start]
            for _ in range(100):
                nxt = rng.choice(edges[path[-1]])
                if nxt in path:
                    path = path[: path.index(nxt) + 1]
                else:
                    path.append(nxt)
                if nxt in visited:
                    break
            else:
                break  # Retry the whole tree.
            exits.update(itertools.pairwise(path))
            visited.update(path)
        else:
            return exits
    raise RuntimeError("Could not construct a spanning tree for the cyclic shuffle")


def _cycle(flank, rng):
    """Return an Eulerian circuit with the original cyclic dinucleotide counts."""
    if len(flank) < 3:
        return _permutation(flank, rng)
    edges = {}
    for x, y in zip(flank, flank[1:] + flank[:1]):
        edges.setdefault(x, []).append(y)
    exits = _last_exits(edges, flank[0], rng)
    for vertex, options in edges.items():
        if vertex in exits:
            options.remove(exits[vertex])
        rng.shuffle(options)
        if vertex in exits:
            options.append(exits[vertex])
        options.reverse()  # pop() now traverses exits in their sampled order.
    walk = [flank[0]]
    for _ in flank:
        walk.append(edges[walk[-1]].pop())
    cycle = "".join(walk[:-1])
    offset = rng.randrange(len(cycle))
    return cycle[offset:] + cycle[:offset]


def _cut(cycle, site, right_length, chain, rng):
    """Choose a cut weighted by gained junctions divided by removed cycle steps."""
    n = len(cycle)
    if n < 2:
        return cycle
    left, right = right_length < n, right_length > 0
    weights = []
    for cut in range(n):
        weight = chain[cycle[cut - 1]][site[0]] if left else 1.0
        if right:
            weight *= chain[site[-1]][cycle[cut]]
        weight /= chain[cycle[cut - 1]][cycle[cut]]
        if left and right:
            # There is a second break between the outer ends of the window span.
            outer = (cut + right_length) % n
            weight /= chain[cycle[outer - 1]][cycle[outer]]
        weights.append(weight)
    cut = rng.choices(range(n), weights=weights)[0]
    return cycle[cut:] + cycle[:cut]


def _reorder(site, left, right, chain, rng):
    """Metropolis swaps preserve base counts while updating local step probabilities."""
    x = list(_permutation(site, rng))
    n = len(x)
    if n == 1:
        return site
    logp = {a: {b: math.log(chain[a][b]) for b in BASES} for a in BASES}

    def touching(i):
        previous = x[i - 1] if i else left
        following = x[i + 1] if i + 1 < n else right
        incoming = logp[previous][x[i]] if previous else 0.0
        outgoing = logp[x[i]][following] if following else 0.0
        return incoming + outgoing

    def affected(i, j):
        score = touching(i) + touching(j)
        if abs(i - j) == 1:  # Both positions counted the same step.
            score -= logp[x[min(i, j)]][x[max(i, j)]]
        return score

    for _ in range(40 * n):
        i, j = rng.randrange(n), rng.randrange(n)
        if x[i] == x[j]:
            continue
        before = affected(i, j)
        x[i], x[j] = x[j], x[i]
        change = affected(i, j) - before
        if change < 0 and rng.random() >= math.exp(change):
            x[i], x[j] = x[j], x[i]
    return "".join(x)


class Site:
    """One local reference at a one-based interval end b, including the 2-nt margin."""

    def __init__(self, sequence, b, W=300, u=30):
        sequence = clean_sequence(sequence)
        if not (1 <= u <= W and u <= b <= len(sequence)):
            raise ValueError("Invalid site or interval length")
        start = b - u
        lo, hi = max(0, b - W), min(len(sequence), start + W)
        self.left = sequence[lo:start]
        self.target = sequence[start:b]
        self.right = sequence[b:hi]
        self.before = sequence[max(0, lo - 2) : lo]
        self.after = sequence[hi : hi + 2]
        self.local_end = b - lo + len(self.before)
        self.chain = _chain(
            self.right + self.left,
            sequence[max(0, lo - CONTEXT_CAP) : lo],
            sequence[hi : hi + CONTEXT_CAP],
        )
        self.W = W

    def draw(self, rng: random.Random):
        target = _permutation(self.target, rng)
        cycle = _cycle(self.right + self.left, rng)
        nr = len(self.right)
        for _ in range(1 if len(target) == 1 else 10):
            cycle = _cut(cycle, target, nr, self.chain, rng)
            right, left = cycle[:nr], cycle[nr:]
            target = _reorder(
                target, left[-1:] or self.before[-1:], right[:1] or self.after[:1], self.chain, rng
            )
        return self.before + left + target + right + self.after

    def refold(self, draws, seed, L=150):
        """Refold a multi-FASTA batch and return per-nt energy at this endpoint only."""
        if draws < 1:
            raise ValueError("At least one draw is required")
        rng = random.Random(seed)
        u = len(self.target)
        pieces = [self.draw(rng) for _ in range(draws)]
        fasta = "".join(f">r{i}\n{piece}\n" for i, piece in enumerate(pieces))
        with TemporaryDirectory(prefix="rnaplfold-shuffles-") as work:
            subprocess.run(
                ["RNAplfold", "-W", str(self.W), "-L", str(L), "-u", str(u), "-O"],
                cwd=work,
                input=fasta,
                text=True,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            return np.array(
                [
                    read_openen(Path(work) / f"r{i}_openen", [u], len(piece))[u][self.local_end - 1]
                    for i, piece in enumerate(pieces)
                ]
            )
