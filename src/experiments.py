"""Controlled scenarios and statistical summaries."""

import itertools
import math
from dataclasses import replace

import numpy as np
import pandas as pd

from .distributions import mean_time
from .rng import StreamRNG, seeds_for
from .simulator import Scenario, simulate
from .statistics import acf, batches, interval, paired, queue_bins, warmup


def exponential(rate):
    return {"name": "exponential", "rate": rate}


def summary(df, keys, metrics):
    rows = []
    for group, frame in df.groupby(keys, sort=False):
        row = dict(zip(keys, group, strict=True))
        for col in metrics:
            stat = interval(frame[col])
            row[col] = stat["mean"]
            row[col + "_hw"] = stat["halfwidth"]
        rows.append(row)
    return pd.DataFrame(rows)


def scenario(cfg, policy, servers):
    model, exp = cfg["model"], cfg["experiment"]
    return Scenario(
        exp["horizon"],
        exp["warmup"],
        servers,
        policy,
        model["sla_threshold"],
        model["assignment"],
        model["priority_probability"],
    )


def simulate_policy(cfg, dist, policy, c, rho, rep, group, **kwargs):
    mu = 1 / (mean_time(dist) * c * rho)
    rng = StreamRNG(seeds_for(cfg["seed"], group, rep))
    return simulate(scenario(cfg, policy, c), dist, exponential(mu), rng, **kwargs)


def main_study(cfg, dist):
    model, exp = cfg["model"], cfg["experiment"]
    c, rho = model["servers"], model["target_rho"]
    rows, classes, paths = [], [], []
    for r in range(1, exp["replications"] + 1):
        for p in "ABCD":
            first = p == "A" and r == 1
            result = simulate_policy(
                cfg,
                dist,
                p,
                c,
                rho,
                r,
                "main",
                record=p == "A",
                trace_limit=350 if first else 0,
            )
            rows.append(dict(policy=p, rep=r, **result.metrics))
            if p == "D" and len(result.classes) != 2:
                raise ValueError(
                    "A priority class was empty. Increase the horizon or check the class probability."
                )
            classes.extend(
                dict(priority=k, rep=r, **v) for k, v in result.classes.items()
            )
            if p == "A":
                paths.append(queue_bins(result.trajectory, exp["horizon"]))
            if first:
                trace = pd.DataFrame(result.trace).astype(
                    {"server": "Int64", "started": "Int64"}
                )
    long_run = simulate(
        replace(scenario(cfg, "A", c), horizon=exp["diagnostic_horizon"]),
        dist,
        exponential(1 / (mean_time(dist) * c * rho)),
        StreamRNG(seeds_for(cfg["seed"], "main", 50)),
    )
    x = long_run.responses
    diagnostic = batches(x, exp["batch_size"])
    diagnostic["acf"] = acf(x, min(200, len(x) - 1))
    diagnostic["cohort"] = len(x)
    df = pd.DataFrame(rows)
    per_class = pd.DataFrame(classes)
    measures = ["mean_response", "mean_wait", "p95", "p99", "violation"]
    stats = summary(
        df, ["policy"], measures + ["mean_queue", "mean_system", "utilization"]
    )
    stats["relative_hw"] = stats.mean_response_hw / stats.mean_response
    stats["precision_met"] = stats.relative_hw <= exp["relative_halfwidth"]
    class_stats = summary(per_class, ["priority"], measures)
    contrasts = {}
    for value in ("mean_response", "p99", "violation"):
        means = df.pivot(index="rep", columns="policy", values=value)
        contrasts[value] = {p: paired(means.A, means[p]) for p in "BCD"}
    init = warmup(paths, exp["horizon"], exp["warmup"], df[df.policy == "A"])
    return {
        "statistics": stats,
        "replication_metrics": df,
        "trace": trace,
        "priority": class_stats,
        "priority_replications": per_class,
        "paired": contrasts,
        "batch_means": diagnostic,
        "warmup": init,
        "model": {
            "arrival": dist,
            "lambda": 1 / mean_time(dist),
            "mu": 1 / (mean_time(dist) * c * rho),
            "rho": rho,
            "servers": c,
        },
    }


def sensitivity(cfg, fit):
    sweep = cfg["sensitivity"]
    model = cfg["model"]
    reps = range(1, sweep["replications"] + 1)
    rows = []
    for c, rho, p in itertools.product(sweep["servers"], sweep["loads"], "AB"):
        for r in reps:
            result = simulate_policy(cfg, fit["arrival"], p, c, rho, r, "sweep")
            rows.append(dict(servers=c, rho=rho, policy=p, rep=r, **result.metrics))
    frame = pd.DataFrame(rows)
    stats = summary(
        frame, ["servers", "rho", "policy"], ["mean_response", "mean_wait", "violation"]
    )
    stats["mu"] = 1 / (mean_time(fit["arrival"]) * stats.rho * stats.servers)
    robustness = []
    for name in dict.fromkeys((fit["selected"], "gamma", "weibull")):
        for p, r in itertools.product("ABCD", reps):
            result = simulate_policy(
                cfg,
                fit["candidates"][name]["parameters"],
                p,
                model["servers"],
                model["target_rho"],
                r,
                "sweep",
            )
            robustness.append(
                {
                    "family": name,
                    "policy": p,
                    "rep": r,
                    "mean_response": result.metrics["mean_response"],
                }
            )
    alt = pd.DataFrame(robustness)
    return {
        "sensitivity": stats,
        "sensitivity_replications": frame,
        "input_sensitivity": summary(alt, ["family", "policy"], ["mean_response"]),
        "input_replications": alt,
    }


def mmc(lam, mu, c):
    if not (type(c) is int and c > 0 and 0 < lam < c * mu < math.inf):
        raise ValueError("Expected stable M/M/c rates.")
    load = lam / mu
    rho = load / c
    tail = load**c / (math.factorial(c) * (1 - rho))
    delay = tail / (sum(load**j / math.factorial(j) for j in range(c)) + tail)
    wq = delay / (c * mu - lam)
    return {
        "mean_wait": wq,
        "mean_response": wq + 1 / mu,
        "utilization": rho,
        "mean_system": lam * (wq + 1 / mu),
        "mean_queue": lam * wq,
    }


def reference_run(
    cfg, group, r, lam=0.8, mu=1.0, servers=1, cap=None, anti=False, service=None
):
    e = cfg["validation"]
    scenario = Scenario(e["horizon"], e["warmup"], servers, "A", capacity=cap)
    rng = StreamRNG(seeds_for(cfg["seed"], group, r), antithetic=anti)
    return simulate(scenario, exponential(lam), service or exponential(mu), rng).metrics


def validation(cfg):
    cases = {
        "MM1": (0.8, 1.0, 1, None),
        "MM2": (0.9, 1.0, 2, None),
        "light": (0.01, 1.0, 1, None),
        "heavy": (0.95, 1.0, 1, None),
        "split": (0.8, 0.5, 2, None),
        "limited": (0.8, 1.0, 1, 5),
        "MG1": (0.8, 1.0, 1, None),
    }
    rows, checks = [], {}
    for case, (lam, mu, c, cap) in cases.items():
        theory = mmc(lam, mu, c)
        service = None
        if cap:
            rho = lam / mu
            theory = {"loss_rate": (1 - rho) * rho**cap / (1 - rho ** (cap + 1))}
        if case == "MG1":
            service = {"name": "gamma", "shape": 2.0, "scale": 0.5}
            wq = lam * 1.5 / (2 * (1 - lam))
            theory = {
                "mean_wait": wq,
                "mean_response": wq + 1,
                "mean_system": lam * (wq + 1),
                "utilization": lam,
            }
        runs = [
            reference_run(cfg, "validation", r, lam, mu, c, cap, service=service)
            for r in range(1, cfg["validation"]["replications"] + 1)
        ]
        rows.extend(dict(case=case, rep=r, **m) for r, m in enumerate(runs, 1))
        metrics = {}
        for col in (
            "mean_response",
            "mean_wait",
            "mean_queue",
            "mean_system",
            "utilization",
            "loss_rate",
        ):
            item = interval([m[col] for m in runs])
            if col in theory:
                item.update(
                    theory=theory[col],
                    error=item["mean"] - theory[col],
                    covered=bool(item["lower"] <= theory[col] <= item["upper"]),
                )
            metrics[col] = item
        checks[case] = {
            "arrival_rate": lam,
            "service": service or exponential(mu),
            "servers": c,
            "capacity": cap,
            "metrics": metrics,
        }
    return {"validation_results": checks, "validation_replications": pd.DataFrame(rows)}


def variance_reduction(cfg):
    reps = range(1, cfg["validation"]["replications"] + 1)
    pilot = pd.DataFrame([reference_run(cfg, "pilot", r) for r in reps])
    x = pilot.mean_response - pilot.mean_wait
    beta = pilot.mean_response.cov(x) / x.var()
    rows = []
    for r in reps:
        main = reference_run(cfg, "validation", r)
        other = reference_run(cfg, "comparison", r)
        anti = reference_run(cfg, "validation", r, anti=True)
        a, b = main["mean_response"], other["mean_response"]
        control = (a + b - main["mean_wait"] - other["mean_wait"]) / 2
        rng = StreamRNG(seeds_for(cfg["seed"], "diagnostics", r))
        u = np.array([rng.u("service") for _ in range(500)])
        v = (u + np.arange(len(u))) / len(u)
        rows.append(
            {
                "rep": r,
                "plain": (a + b) / 2,
                "antithetic": (a + anti["mean_response"]) / 2,
                "controlled": (a + b) / 2 - beta * (control - 1),
                "simple_service": -np.log1p(-u).mean(),
                "stratified_service": -np.log1p(-v).mean(),
            }
        )
    frame = pd.DataFrame(rows)
    table = {}
    for name in frame.columns[1:]:
        baseline = "simple_service" if name.endswith("_service") else "plain"
        table[name] = dict(
            **interval(frame[name]),
            variance=frame[name].var(),
            ratio=frame[baseline].var() / frame[name].var(),
        )
    return {
        "variance_reduction": {"pilot_beta": beta, "estimators": table},
        "variance_replications": frame,
    }
