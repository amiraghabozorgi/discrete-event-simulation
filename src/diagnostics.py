"""Reproducible generator checks and worked examples of variate generation."""

import math

import numpy as np
from scipy import stats

from .distributions import (
    box_muller,
    gamma,
    inv_exponential,
    inv_triangular,
    inv_weibull,
    poisson,
)
from .rng import LCG, seeds_for


def chi(counts, probabilities=None):
    observed = np.asarray(counts)
    expected = (
        None if probabilities is None else np.array(probabilities) * observed.sum()
    )
    test = stats.chisquare(observed, expected)
    return {
        "stat": test.statistic,
        "p": test.pvalue,
        "df": len(counts) - 1,
        "counts": observed.tolist(),
    }


def rng_diagnostics(seed):
    initial = seeds_for(seed, "diagnostics", 1)["interarrival"]
    rng = LCG(initial)
    u = np.array([rng.rand() for _ in range(50000)])
    ks = stats.kstest(u, "uniform")
    bits = u > 0.5
    runs = 1 + np.count_nonzero(bits[1:] != bits[:-1])
    n1 = int(bits.sum())
    n0 = len(u) - n1
    a = 2 * n1 * n0 / len(u)
    z = (runs - 1 - a) / math.sqrt(a * (a - 1) / (len(u) - 1))
    gaps = np.diff(np.flatnonzero((u >= 0.2) & (u < 0.8))) - 1
    obs = np.bincount(np.minimum(gaps, 8), minlength=9)
    gap = chi(obs, [0.6 * 0.4**i for i in range(8)] + [0.4**8])
    grid = np.histogram2d(u[::2], u[1::2], bins=10, range=[[0, 1], [0, 1]])[0]
    # Count distinct digits in five-digit hands; combine one and two distinct digits.
    digits = np.floor(u[:, None] * 10 ** np.arange(1, 6)).astype(int) % 10
    unique = 1 + (np.diff(np.sort(digits, axis=1), axis=1) > 0).sum(axis=1)
    poker = chi(np.bincount(np.maximum(unique, 2))[2:], [0.0136, 0.18, 0.504, 0.3024])
    replay = LCG(initial)
    return {
        "n": len(u),
        "ks": {"stat": ks.statistic, "p": ks.pvalue},
        "histogram": chi(np.histogram(u, 20, range=(0, 1))[0]),
        "lag1": np.corrcoef(u[:-1], u[1:])[0, 1],
        "runs": {"stat": z, "p": 2 * stats.norm.sf(abs(z)), "count": int(runs)},
        "gap": gap,
        "grid": chi(grid.ravel()),
        "poker": poker,
        "first10": u[:10].tolist(),
        "replay": bool(np.array_equal(u[:10], [replay.rand() for _ in range(10)])),
    }, u


def examples(seed):
    laws = {
        "Exponential": (
            lambda draw: inv_exponential(draw(), 2),
            stats.expon(scale=0.5),
        ),
        "Weibull": (
            lambda draw: inv_weibull(draw(), 1.5, 1.2),
            stats.weibull_min(1.5, scale=1.2),
        ),
        "Triangular": (
            lambda draw: inv_triangular(draw(), 0, 2, 1),
            stats.triang(0.5, scale=2),
        ),
        "Normal": (lambda draw: box_muller(draw(), draw())[0], stats.norm()),
        "Lognormal": (
            lambda draw: math.exp(0.5 * box_muller(draw(), draw())[0]),
            stats.lognorm(0.5),
        ),
        "Poisson": (lambda draw: poisson(3, draw), stats.poisson(3)),
        "Gamma": (lambda draw: gamma(2.0, 1.5, draw), stats.gamma(2, scale=1.5)),
    }
    manual, samples = {}, {}
    for r, (name, (sample, law)) in enumerate(laws.items(), 2):
        rng = LCG(seeds_for(seed, "diagnostics", r)["interarrival"])
        inputs = []

        def draw(inputs=inputs, rng=rng):
            inputs.append(rng.rand())
            return inputs[-1]

        rows = []
        for _ in range(3):
            inputs.clear()
            value = sample(draw)
            rows.append({"u": inputs.copy(), "x": value})
        x = np.array(
            [row["x"] for row in rows] + [sample(rng.rand) for _ in range(4997)]
        )
        manual[name] = {
            "examples": rows,
            "mean": x.mean(),
            "target": law.mean(),
            "n": len(x),
        }
        samples[name] = (x, law)
    return manual, samples
