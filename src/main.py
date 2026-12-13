"""Reproduce the numeric study and its figures."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd

from .diagnostics import examples, rng_diagnostics
from .experiments import (
    main_study,
    scenario,
    sensitivity,
    validation,
    variance_reduction,
)
from .fitting import fit, read_data
from .plots import render
from .rng import GROUPS, REPS, seeds_for
from .simulator import Scenario

ROOT = Path(__file__).resolve().parents[1]


def validate(cfg):
    schema = {
        "model": {
            "servers",
            "target_rho",
            "assignment",
            "priority_probability",
            "sla_threshold",
        },
        "experiment": {
            "horizon",
            "warmup",
            "replications",
            "batch_size",
            "diagnostic_horizon",
            "relative_halfwidth",
        },
        "sensitivity": {"loads", "servers", "replications"},
        "validation": {"horizon", "warmup", "replications"},
    }
    if not isinstance(cfg, dict) or set(cfg) != set(schema) | {
        "seed",
        "bootstrap_samples",
        "data",
    }:
        raise ValueError("Unexpected or missing configuration fields.")
    for key, fields in schema.items():
        if not isinstance(cfg[key], dict) or set(cfg[key]) != fields:
            raise ValueError(f"Unexpected or missing {key} fields.")
    model, e, s, v = (
        cfg[k] for k in ("model", "experiment", "sensitivity", "validation")
    )
    seeds_for(cfg["seed"], "main", 1)
    for section in (e, s, v):
        reps = section["replications"]
        if type(reps) is not int or not 2 <= reps <= REPS - (section is e):
            raise ValueError("Use 2–49 main replications and 2–50 for other studies.")
    scenario(cfg, "A", model["servers"])
    Scenario(v["horizon"], v["warmup"], 1, "A")
    Scenario(e["diagnostic_horizon"], e["warmup"], model["servers"], "A")
    if (
        type(e["batch_size"]) is not int
        or e["batch_size"] < 1
        or not 0 < e["relative_halfwidth"] < 1
    ):
        raise ValueError("Invalid batch size or relative precision.")
    if not 0 < model["priority_probability"] < 1:
        raise ValueError("The priority comparison requires both classes.")
    for key in ("servers", "loads"):
        values = s[key]
        if (
            not isinstance(values, list)
            or not values
            or len(set(values)) != len(values)
        ):
            raise ValueError("Use nonempty grids with distinct values.")
    for c in s["servers"]:
        scenario(cfg, "A", c)
    if any(not 0 < x < 1 for x in [model["target_rho"], *s["loads"]]):
        raise ValueError("All target loads must be strictly between zero and one.")


def compute(cfg, data):
    print("Fitting arrival models", flush=True)
    fit_result = fit(data, cfg["seed"], cfg["bootstrap_samples"])
    checks, u = rng_diagnostics(cfg["seed"])
    samples, variates = examples(cfg["seed"])
    out = {
        "distribution_fit": fit_result,
        "rng_tests": checks,
        "manual_samples": samples,
    }
    for function, args in [
        (main_study, [fit_result["arrival"]]),
        (sensitivity, [fit_result]),
        (validation, []),
        (variance_reduction, []),
    ]:
        print(function.__name__.replace("_", " ").capitalize(), flush=True)
        out.update(function(cfg, *args))
    return out, u, variates


def run(config_path, output):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    validate(cfg)
    source = config_path.parent / cfg["data"]
    data = read_data(source)
    out, u, variates = compute(cfg, data)
    allocations = {
        "main": cfg["experiment"]["replications"],
        "sweep": cfg["sensitivity"]["replications"],
        "diagnostics": max(8, cfg["validation"]["replications"]),
        "fit": 4,
    }
    out["seeds"] = pd.DataFrame(
        [
            dict(group=g, rep=r, **seeds_for(cfg["seed"], g, r))
            for g in GROUPS
            for r in range(1, REPS + 1)
            if r <= allocations.get(g, cfg["validation"]["replications"])
            or (g == "main" and r == 50)
        ]
    )
    out["run"] = {
        "settings": cfg,
        "data_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        for key, value in out.items():
            if isinstance(value, pd.DataFrame):
                value.to_csv(stage / f"{key}.csv", index=False, lineterminator="\n")
            else:
                (stage / f"{key}.json").write_text(
                    json.dumps(value, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
        render(stage / "figures", out, data, u, variates)
        for path in stage.rglob("*"):
            if path.is_file():
                target = output / path.relative_to(stage)
                target.parent.mkdir(exist_ok=True, parents=True)
                path.replace(target)
    print(f"Results written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    try:
        run(args.config, args.output)
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        AttributeError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
