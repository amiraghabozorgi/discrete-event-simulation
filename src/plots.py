"""Generate the report figures from the same observations as the tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .fitting import FAMILIES

BLUE, TEAL, ORANGE, INK = "#236399", "#128275", "#c15d20", "#192e45"
LABELS = ["A   Pooled", "B   Round robin", "C   Shortest", "D   Priority"]


def save(fig, path, preview=False):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#acbac5")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e9ee", linewidth=0.7)
    fig.tight_layout(pad=1.1)
    fig.savefig(
        path.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None}
    )
    if preview:
        fig.savefig(path.with_suffix(".png"), dpi=170)
    plt.close(fig)


def inputs(folder, x, fit):
    name = fit["selected"]
    family = FAMILIES[name]
    law = family(*family.fit(x, floc=0))
    grid = np.linspace(0.001, x.max() * 1.04, 400)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].hist(x, bins=25, density=True, color=BLUE, alpha=0.72, label="Observed")
    ax[0].plot(grid, law.pdf(grid), color=ORANGE, label=name.title())
    ax[0].set(
        title="Interarrival density", xlabel="Time between arrivals", ylabel="Density"
    )
    ax[1].step(
        np.r_[0, np.sort(x)],
        np.arange(len(x) + 1) / len(x),
        where="post",
        label="Observed",
        color=BLUE,
    )
    ax[1].plot(grid, law.cdf(grid), color=ORANGE, label=name.title())
    ax[1].set(
        title="Cumulative probability",
        xlabel="Time between arrivals",
        ylabel="Probability",
    )
    for a in ax:
        a.legend()
    save(fig, folder / "interarrival")
    fig, ax = plt.subplots(figsize=(6.3, 3.65))
    q = law.ppf((np.arange(len(x)) + 0.5) / len(x))
    extent = max(q.max(), x.max())
    ax.plot([0, extent], [0, extent], color=ORANGE, label="Equal quantiles")
    ax.scatter(q, np.sort(x), s=12, color=BLUE, label="Observed")
    ax.set(
        title="Interarrival quantiles",
        xlabel=name.title() + " quantile",
        ylabel="Sample quantile",
    )
    ax.legend()
    save(fig, folder / "quantiles")


def generators(folder, u, samples):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].hist(
        u,
        bins=20,
        range=(0, 1),
        density=True,
        color=BLUE,
        alpha=0.75,
        label="Generated",
    )
    ax[0].axhline(1, color=ORANGE, label="Uniform density")
    ax[0].set(
        title="Marginal distribution",
        xlabel="Uniform draw",
        ylabel="Density",
        ylim=(0, 1.35),
    )
    ax[1].scatter(u[:2500], u[1:2501], s=4, alpha=0.45, color=TEAL, label="2,500 pairs")
    ax[1].set(
        title="Successive draws",
        xlabel="Current draw",
        ylabel="Next draw",
        ylim=(0, 1.25),
    )
    for a in ax:
        a.legend(loc="upper right", ncol=2, fontsize=9)
    save(fig, folder / "uniforms")
    for file, names in (
        ("inverse", ["Exponential", "Weibull", "Triangular"]),
        ("variates", ["Normal", "Lognormal", "Poisson", "Gamma"]),
    ):
        n = len(names)
        fig, axes = plt.subplots(
            1 if n == 3 else 2,
            3 if n == 3 else 2,
            figsize=(11, 3.6) if n == 3 else (9, 6.6),
        )
        for ax, name in zip(axes.flat, names, strict=True):
            x, law = samples[name]
            discrete = name == "Poisson"
            if discrete:
                k = np.arange(x.max() + 1)
                ax.bar(
                    k, np.bincount(x) / len(x), color=BLUE, alpha=0.7, label="Sample"
                )
                ax.plot(k, law.pmf(k), "o", ms=4, color=ORANGE, label="Theory")
            else:
                ax.hist(x, bins=32, density=True, color=BLUE, alpha=0.7, label="Sample")
                grid = np.linspace(x.min(), x.max(), 300)
                ax.plot(grid, law.pdf(grid), color=ORANGE, label="Theory")
            ax.set(
                title=name,
                xlabel="Value",
                ylabel="Probability" if discrete else "Density",
            )
            ax.legend(fontsize=9)
        save(fig, folder / file)


def outcomes(folder, out):
    frame = out["statistics"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0))
    for ax, col, title, color in zip(
        axes,
        ["mean_response", "p99"],
        ["Mean response time", "99th percentile"],
        [BLUE, TEAL],
        strict=True,
    ):
        x = np.arange(len(frame))
        ax.bar(
            x,
            frame[col],
            width=0.62,
            color=color,
            yerr=frame[col + "_hw"],
            capsize=4,
            error_kw={"ecolor": INK, "elinewidth": 1.3},
            label="95% confidence interval",
        )
        top = max(frame[col] + frame[col + "_hw"])
        for j, (m, h) in enumerate(zip(frame[col], frame[col + "_hw"], strict=True)):
            ax.text(
                j,
                m + h + 0.035 * top,
                f"{m:.2f}",
                ha="center",
                fontweight="bold",
                color=INK,
            )
        ax.set_xticks(x, LABELS, fontsize=9)
        ax.set(title=title, ylabel="Time units", ylim=(0, top * 1.35))
        ax.legend(loc="upper right", fontsize=9)
    save(fig, folder / "policy_response", preview=True)
    s = out["sensitivity"]
    counts = sorted(s.servers.unique())
    fig, axes = plt.subplots(
        1, len(counts), figsize=(4 * len(counts), 4), squeeze=False, sharey=True
    )
    for ax, c in zip(axes.flat, counts, strict=True):
        for p, col, marker in (("A", BLUE, "o"), ("B", ORANGE, "s")):
            part = s[(s.servers == c) & (s.policy == p)].sort_values("rho")
            ax.errorbar(
                part.rho,
                part.mean_response,
                yerr=part.mean_response_hw,
                marker=marker,
                fillstyle="none" if p == "B" else "full",
                linestyle="--" if p == "B" else "-",
                color=col,
                capsize=3,
                label=p,
            )
        ax.set(
            title=f"{c} server" + ("s" if c != 1 else ""),
            xlabel="Target utilization",
            xticks=part.rho,
        )
        ax.legend(loc="upper left")
    axes[0, 0].set_ylabel("Mean response time")
    save(fig, folder / "sensitivity")
    w = out["warmup"]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    time = (np.arange(len(w["welch"])) + w["moving_window"] / 2) * w["bin_width"]
    ax.plot(time, w["welch"], color=BLUE, label="Five-bin moving average")
    ax.axvline(w["configured"], color=ORANGE, linestyle="--", label="Warm-up cutoff")
    ax.set(
        title="Pooled queue across replications",
        xlabel="Simulation time",
        ylabel="Mean jobs waiting",
    )
    ax.legend(ncol=2, fontsize=9, loc="upper right")
    ax.set_ylim(0, max(w["welch"]) * 1.24)
    save(fig, folder / "warmup")
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.plot(out["batch_means"]["acf"], color=TEAL, label="Policy A")
    ax.set(
        title="Response time by arrival order",
        xlabel="Lag in admitted requests",
        ylabel="Autocorrelation",
        ylim=(0, 1.05),
    )
    ax.legend()
    save(fig, folder / "autocorrelation")
    tr = out["trace"]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.step(
        np.r_[0, tr.time],
        np.r_[0, tr.waiting],
        where="post",
        color=BLUE,
        label="Policy A",
    )
    ax.set(
        title=f"First {len(tr)} events", xlabel="Simulation time", ylabel="Jobs waiting"
    )
    ax.legend()
    save(fig, folder / "queue")


def render(folder, out, x, u, samples):
    folder.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.labelcolor": INK,
            "text.color": INK,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    ):
        inputs(folder, x, out["distribution_fit"])
        generators(folder, u, samples)
        outcomes(folder, out)
