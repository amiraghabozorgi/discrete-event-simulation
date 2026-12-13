"""Populate the report's numeric tables from the saved reference experiment."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
TABLES = ROOT / "report" / "tables"


def load(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def rows(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8") as file:
        yield from csv.DictReader(file)


def pm(row, key, dec=3, scale=1):
    m, h = (scale * float(row[name]) for name in (key, key + "_hw"))
    return f"${m:.{dec}f}\\pm {h:.{dec}f}$"


def tables():
    raw = load("distribution_fit")
    tests = load("rng_tests")
    valid = load("validation_results")
    paired = load("paired")["mean_response"]
    samples = load("manual_samples")
    t = {}
    t["fit"] = [
        [
            name.title(),
            f"{d['ks']:.5f}",
            f"{d['ks_p']:.4f}",
            f"{d['chi2']:.3f}",
            f"{d['chi_p']:.4f}",
            f"{d['aic']:.2f}",
            f"{d['bic']:.2f}",
        ]
        for name, d in raw["candidates"].items()
    ]
    labels = {
        "ks": "Uniform KS",
        "histogram": "20-bin uniformity",
        "runs": "Runs around 0.5",
        "gap": "Gaps",
        "grid": "Serial grid",
        "poker": "Five-digit hands",
    }
    t["generator"] = [
        [
            title,
            f"{tests[k]['stat']:.5f}",
            str(tests[k].get("df", "--")),
            f"{tests[k]['p']:.4f}",
        ]
        for k, title in labels.items()
    ]
    t["samples"] = []
    for name, d in samples.items():
        for j, s in enumerate(d["examples"]):
            t["samples"].append(
                [
                    name if j == 0 else "",
                    ", ".join(f"{u:.4f}" for u in s["u"]),
                    f"{s['x']:.4f}",
                ]
            )
    t["benchmarks"] = []
    for key, title in (("MM1", "M/M/1"), ("MM2", "M/M/2"), ("MG1", "M/G/1")):
        for i, (metric, symbol) in enumerate(
            [
                ("mean_wait", "$W_q$"),
                ("mean_response", "$W$"),
                ("utilization", "$\\rho$"),
                ("mean_system", "$L$"),
            ]
        ):
            d = valid[key]["metrics"][metric]
            t["benchmarks"].append(
                [
                    title if i == 0 else "",
                    symbol,
                    f"{d['theory']:.4f}",
                    f"{d['mean']:.4f}",
                    f"[{d['lower']:.4f}, {d['upper']:.4f}]",
                    f"${d['error']:+.4f}$",
                ]
            )
    t["policies"] = [
        [
            d["policy"],
            pm(d, "mean_response"),
            pm(d, "mean_wait"),
            pm(d, "mean_queue"),
            pm(d, "utilization", 2, 100),
        ]
        for d in rows("statistics")
    ]
    t["tails"] = [
        [label, pm(d, "p95", 2), pm(d, "p99", 2), pm(d, "violation", 2, 100)]
        for label, d in [(v["policy"], v) for v in rows("statistics")]
        + [("D, " + v["priority"], v) for v in rows("priority")]
    ]
    t["paired"] = []
    for p, d in paired.items():
        f, e = f"{d['p']:.2e}".split("e")
        prob = f"${f}\\times 10^{{{int(e)}}}$" if d["p"] < 0.001 else f"{d['p']:.4f}"
        t["paired"].append(
            [
                f"A minus {p}",
                f"${d['mean']:.4f}$",
                f"${d['t']:.3f}$",
                prob,
                f"$[{d['lower']:.4f}, {d['upper']:.4f}]$",
            ]
        )
    t["sweep"] = []
    sweep = {(r["servers"], r["rho"], r["policy"]): r for r in rows("sensitivity")}
    for c, rho, p in sweep:
        if p == "A":
            a, b = sweep[c, rho, "A"], sweep[c, rho, "B"]
            t["sweep"].append(
                [
                    c,
                    rho,
                    f"{float(a['mu']):.4f}",
                    pm(a, "mean_response"),
                    pm(b, "mean_response"),
                ]
            )
    t["stress"] = []
    for key, label in (
        ("light", "Light load"),
        ("heavy", "Heavy load"),
        ("MM1", "One server at rate 1"),
        ("split", "Two servers at rate 0.5"),
        ("limited", "One server, capacity 5"),
    ):
        v = valid[key]
        rho = v["arrival_rate"] / (v["servers"] * v["service"]["rate"])
        m = v["metrics"]
        wait = m["mean_wait"]
        loss = m["loss_rate"]["mean"]
        t["stress"].append(
            [
                label,
                f"{rho:.2f}",
                f"${wait['mean']:.4f}\\pm{wait['halfwidth']:.4f}$",
                f"{m['mean_response']['mean']:.4f}",
                f"{100 * loss:.2f}" if loss else "0",
            ]
        )
    t["variance"] = []
    for key, label in (
        ("plain", "Plain pair"),
        ("antithetic", "Antithetic pair"),
        ("controlled", "Control variate"),
    ):
        result = load("variance_reduction")["estimators"][key]
        t["variance"].append(
            [
                label,
                f"${result['mean']:.4f}\\pm{result['halfwidth']:.4f}$",
                f"{result['variance']:.5f}",
                f"{result['ratio']:.3f}",
            ]
        )
    d = raw["descriptive"]
    t["descriptive"] = [
        [
            str(d["n"]),
            *[f"{d[k]:.3f}" for k in ("minimum", "median")],
            f"{d['mean']:.5f}",
            f"{d['maximum']:.3f}",
            *[f"{d[k]:.5f}" for k in ("variance", "std", "cv")],
        ]
    ]
    t["full"] = [
        [
            row["policy"],
            row["rep"],
            *[
                f"{float(row[k]):.3f}"
                for k in (
                    "mean_wait",
                    "mean_response",
                    "utilization",
                    "p95",
                    "p99",
                    "violation",
                    "mean_queue",
                )
            ],
            row["completed"],
        ]
        for row in sorted(
            rows("replication_metrics"), key=lambda r: (r["policy"], int(r["rep"]))
        )
    ]
    return {
        name: (r" \\" + "\n").join(" & ".join(row) for row in items) + "\n"
        for name, items in t.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    TABLES.mkdir(exist_ok=True)
    for name, text in tables().items():
        target = TABLES / f"{name}.tex"
        if args.check:
            if target.read_text(encoding="utf-8") != text:
                raise SystemExit(f"Numeric table differs: {name}")
        else:
            target.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
