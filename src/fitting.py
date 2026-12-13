"""Zero-location fits and parametric bootstrap diagnostics for renewal intervals."""

from pathlib import Path

import numpy as np
from scipy import stats

from .rng import BLOCK, LCG, seeds_for

FAMILIES = {
    "exponential": stats.expon,
    "weibull": stats.weibull_min,
    "gamma": stats.gamma,
    "lognormal": stats.lognorm,
}


def read_data(path: Path):
    with path.open(encoding="utf-8-sig") as file:
        if file.readline().strip() != "Index,Interarrival_Time":
            raise ValueError("Expected Index,Interarrival_Time.")
        table = np.loadtxt(file, delimiter=",", ndmin=2, comments=None)
    if (
        table.shape[1] != 2
        or len(table) < 60
        or not np.array_equal(table[:, 0], np.arange(1, len(table) + 1))
    ):
        raise ValueError("Expected at least 60 numbered rows starting at 1.")
    data = table[:, 1]
    if not np.all(np.isfinite(data) & (data > 0)) or np.ptp(data) == 0:
        raise ValueError("Intervals must be positive, finite and nonconstant.")
    return data


def parameters(name, fitted):
    scale = float(fitted[-1])
    if name == "exponential":
        return {"name": name, "rate": 1 / scale}
    if name == "lognormal":
        return {"name": name, "sigma": float(fitted[0]), "mu": float(np.log(scale))}
    return {"name": name, "shape": float(fitted[0]), "scale": scale}


def diagnostics(data, family, fitted):
    u = family.cdf(np.sort(data), *fitted)
    grid = np.arange(len(data)) / len(data)
    ks = max(np.max(grid + 1 / len(data) - u), np.max(u - grid))
    counts = np.histogram(u, bins=12, range=(0, 1))[0]
    expected = len(data) / 12
    return np.array([ks, np.sum((counts - expected) ** 2) / expected])


def fit(data, seed, samples):
    if type(samples) is not int or samples < 1 or len(data) * samples > BLOCK:
        raise ValueError("Bootstrap size must fit in a random-number block.")
    n = len(data)
    mean, sd = data.mean(), data.std(ddof=1)
    summary = {
        "n": n,
        "mean": mean,
        "median": np.median(data),
        "minimum": data.min(),
        "maximum": data.max(),
        "variance": sd**2,
        "std": sd,
        "cv": sd / mean,
        "skewness": stats.skew(data, bias=False),
        "excess_kurtosis": stats.kurtosis(data, bias=False),
        "lag1": np.corrcoef(data[1:], data[:-1])[0, 1],
    }
    candidates = {}
    for i, (name, family) in enumerate(FAMILIES.items(), start=1):
        gen = LCG(seeds_for(seed, "fit", i)["interarrival"])
        fitted = family.fit(data, floc=0)
        obs = diagnostics(data, family, fitted)
        ll = family.logpdf(data, *fitted).sum()
        k = len(fitted) - 1
        hits = np.zeros(2, dtype=int)
        for _ in range(samples):
            uniforms = np.fromiter((gen.rand() for _ in range(n)), float, count=n)
            sample = family.ppf(uniforms, *fitted)
            refit = family.fit(sample, floc=0)
            hits += diagnostics(sample, family, refit) >= obs
        p = (hits + 1) / (samples + 1)
        candidates[name] = {
            "parameters": parameters(name, fitted),
            "ks": obs[0],
            "ks_p": p[0],
            "chi2": obs[1],
            "chi_p": p[1],
            "log_likelihood": ll,
            "aic": 2 * k - 2 * ll,
            "bic": np.log(n) * k - 2 * ll,
        }
    selected = min(candidates, key=lambda name: candidates[name]["ks"])
    return {
        "descriptive": summary,
        "bootstrap_samples": samples,
        "candidates": candidates,
        "selected": selected,
        "arrival": candidates[selected]["parameters"],
    }
