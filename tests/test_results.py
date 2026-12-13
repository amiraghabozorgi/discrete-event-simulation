import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.main import ROOT

RESULTS = ROOT / "results"


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def test_run_matches_input_and_configuration():
    run = read("run.json")
    assert run["settings"] == json.loads((ROOT / "config.json").read_text())
    source = ROOT / run["settings"]["data"]
    assert run["data_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    fit = read("distribution_fit.json")
    assert fit["arrival"] == read("model.json")["arrival"]


def test_saved_policy_summaries_and_paired_tests():
    df = pd.read_csv(RESULTS / "replication_metrics.csv")
    summary = pd.read_csv(RESULTS / "statistics.csv").set_index("policy")
    means = df.pivot(index="rep", columns="policy", values="mean_response")
    assert means.shape == (30, 4)
    for p, frame in df.groupby("policy"):
        for metric in (
            "mean_response",
            "mean_wait",
            "p95",
            "p99",
            "violation",
            "mean_queue",
            "mean_system",
            "utilization",
        ):
            values = frame[metric]
            assert summary.loc[p, metric] == pytest.approx(values.mean())
            assert summary.loc[p, metric + "_hw"] == pytest.approx(
                stats.t.ppf(0.975, 29) * values.sem()
            )
    for col, contrasts in read("paired.json").items():
        sample = df.pivot(index="rep", columns="policy", values=col)
        for other, item in contrasts.items():
            ref = stats.ttest_rel(sample.A, sample[other])
            assert item["t"] == pytest.approx(ref.statistic)
            assert item["p"] == pytest.approx(ref.pvalue, rel=1e-10, abs=0)
            assert item["lower"] == pytest.approx(ref.confidence_interval().low)
            assert item["upper"] == pytest.approx(ref.confidence_interval().high)


def test_trace_and_class_accounting():
    trace = pd.read_csv(RESULTS / "trace.csv")
    assert len(trace) == 350 and trace.time.is_monotonic_increasing
    assert (
        trace.event.map({"arrival": 1, "departure": -1}).cumsum() == trace.in_system
    ).all()
    assert (trace.waiting + trace.servers.str.count("1") == trace.in_system).all()
    df = pd.read_csv(RESULTS / "replication_metrics.csv")
    d = df.loc[df.policy == "D"].set_index("rep")
    classes = pd.read_csv(RESULTS / "priority_replications.csv")
    assert (classes.groupby("rep")["count"].sum() == d.completed).all()
    for col in ("mean_response", "mean_wait", "violation"):
        weighted = (classes[col] * classes["count"]).groupby(
            classes.rep
        ).sum() / d.completed
        assert np.allclose(weighted, d[col])


def test_benchmark_reconciliation():
    records = pd.read_csv(RESULTS / "validation_replications.csv")
    for case, report in read("validation_results.json").items():
        df = records[records.case == case]
        assert len(df) == 20
        assert (df.arrivals == df.lost + df.completed).all()
        for name, value in report["metrics"].items():
            assert df[name].mean() == pytest.approx(value["mean"])
            if "theory" in value:
                assert value["error"] == pytest.approx(value["mean"] - value["theory"])
                assert value["covered"] == (
                    value["lower"] <= value["theory"] <= value["upper"]
                )
