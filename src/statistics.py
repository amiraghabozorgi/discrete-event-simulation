"""Replication inference, batch means and initialization diagnostics."""

import math

import numpy as np
from scipy import stats


def interval(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError(
            "A confidence interval needs at least two finite observations."
        )
    mean = x.mean()
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return {"mean": mean, "halfwidth": half, "lower": mean - half, "upper": mean + half}


def paired(a, b):
    if len(a) != len(b):
        raise ValueError("Match each replication before differencing.")
    d = np.asarray(a) - np.asarray(b)
    result = interval(d)
    if d.std(ddof=1) == 0:
        return dict(**result, t=None, p=None)
    t = d.mean() / d.std(ddof=1) * math.sqrt(len(d))
    return dict(**result, t=t, p=2 * stats.t.sf(abs(t), len(d) - 1))


def acf(values, lags):
    x = np.asarray(values) - np.mean(values)
    denom = np.sum(x * x)
    if not 0 <= lags < len(x) or denom == 0:
        raise ValueError(
            "Autocorrelation needs a varying series longer than the largest lag."
        )
    return [1.0] + [np.sum(x[:-i] * x[i:]) / denom for i in range(1, lags + 1)]


def batches(x, size):
    n = len(x) // size
    if n < 3:
        raise ValueError(
            "Too few complete batches. Increase horizon or reduce batch_size."
        )
    means = np.asarray(x[: n * size]).reshape(n, size).mean(axis=1)
    return dict(
        batch_size=size,
        batches=n,
        discarded=len(x) - n * size,
        lag1=acf(means, 1)[1],
        means=means.tolist(),
        **interval(means),
    )


def queue_bins(trajectory, horizon, bins=200):
    """Integrate the right-continuous step path exactly at bin boundaries."""
    t, q = np.asarray(trajectory).T
    edges = np.linspace(0, horizon, bins + 1)
    cumulative = np.r_[0, np.cumsum(q[:-1] * np.diff(t))]
    loc = np.searchsorted(t, edges, side="right") - 1
    areas = cumulative[loc] + q[loc] * (edges - t[loc])
    return np.diff(areas) / np.diff(edges)


def warmup(paths, horizon, warmup, metrics):
    avg = np.mean(paths, axis=0)
    width = horizon / len(avg)
    n = np.arange(len(avg), 0, -1)[: len(avg) // 2 + 1]
    totals = np.cumsum(avg[::-1])[::-1][: len(n)]
    squares = np.cumsum(avg[::-1] ** 2)[::-1][: len(n)]
    scores = (squares - totals**2 / n) / (n * (n - 1))
    return {
        "bin_width": width,
        "mser_cut": width * int(np.argmin(scores)),
        "configured": warmup,
        "moving_window": 5,
        "welch": np.convolve(avg, np.ones(5) / 5, mode="valid").tolist(),
        "untrimmed": interval(metrics.untrimmed),
        "trimmed": interval(metrics.mean_response),
        "change": paired(metrics.mean_response, metrics.untrimmed),
    }
