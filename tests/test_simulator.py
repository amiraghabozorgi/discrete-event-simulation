import numpy as np
import pytest

from src.experiments import exponential, mmc
from src.rng import StreamRNG, seeds_for
from src.simulator import Scenario, run, simulate
from src.statistics import queue_bins


def scripted(cfg, gaps, work, route=()):
    return run(
        cfg,
        iter(gaps).__next__,
        iter(work).__next__,
        iter(route).__next__,
        trace_limit=50,
        record=True,
    )


def test_cohort_and_time_averages_cross_both_boundaries():
    result = scripted(Scenario(6, 2, 1, "A", sla=5), [1, 1, 4], [4, 2])
    assert result.responses.tolist() == [5]
    assert result.metrics["mean_wait"] == 3
    assert result.metrics["untrimmed"] == 4.5
    assert result.metrics["mean_queue"] == 0.75
    assert result.metrics["mean_system"] == 1.75
    assert result.metrics["utilization"] == 1
    assert result.metrics["violation"] == 0
    assert result.trajectory == [(0, 0), (2, 1), (5, 0), (6, 0)]
    assert np.allclose(queue_bins(result.trajectory, 6, 3), [0, 1, 0.5])


def test_idle_time_after_last_completion_is_counted():
    r = scripted(Scenario(10, 0, 2, "A"), [1, 12], [2])
    assert r.metrics["utilization"] == 0.1


def test_departures_win_ties_and_free_capacity():
    r = scripted(Scenario(6, 0, 1, "A", capacity=1), [1, 1, 1, 10], [2, 9, 1])
    assert [row["event"] for row in r.trace] == [
        "arrival",
        "blocked",
        "departure",
        "arrival",
        "departure",
    ]
    assert r.metrics["lost"] == 1
    assert r.responses.tolist() == [2, 1]


def test_nonpreemptive_priority_overtaking_after_horizon():
    r = scripted(Scenario(4, 0, 1, "D"), [1, 1, 3, 20], [5, 1, 2], [0.7, 0.7, 0.1])
    assert r.responses.tolist() == [5, 7]
    assert r.metrics["arrivals"] == 2
    assert r.metrics["mean_queue"] == 0.5
    assert r.classes["low"]["count"] == 2
    assert [row["started"] for row in r.trace if row["started"]] == [1, 3, 2]


def test_fifo_within_priority_class():
    r = scripted(
        Scenario(10, 0, 1, "D"), [1, 1, 1, 1, 20], [5, 1, 2, 1], [0.7, 0.7, 0.1, 0.2]
    )
    assert [row["started"] for row in r.trace if row["started"]] == [1, 3, 4, 2]
    assert r.responses.tolist() == [5, 8, 5, 5]


@pytest.mark.parametrize("policy,third_wait", [("A", 0), ("B", 6), ("C", 0)])
def test_dispatch_with_one_idle_server(policy, third_wait):
    r = scripted(Scenario(10, 0, 2, policy), [1, 1, 2, 10], [9, 1, 1])
    assert r.responses.tolist() == [9, 1, 1 + third_wait]
    for row in r.trace:
        assert row["in_system"] == row["waiting"] + row["servers"].count("1")


def test_random_routing_checks_correct_queue():
    r = scripted(
        Scenario(6, 0, 2, "B", assignment="random"), [1, 1, 8], [3, 1], [0.9, 0.9]
    )
    assert r.responses.tolist() == [3, 3]
    assert r.trace[2]["started"] == 2


@pytest.mark.parametrize("policy", list("ABCD"))
def test_shared_inputs_and_flow(policy):
    r = simulate(
        Scenario(4000, 400, 2, policy),
        exponential(0.95),
        exponential(0.55),
        StreamRNG(seeds_for(7, "main", 1)),
    )
    base = simulate(
        Scenario(4000, 400, 2, "A"),
        exponential(0.95),
        exponential(0.55),
        StreamRNG(seeds_for(7, "main", 1)),
    )
    assert r.metrics["arrivals"] == base.metrics["completed"] == r.metrics["completed"]
    assert r.metrics["mean_response"] - r.metrics["mean_wait"] == pytest.approx(
        base.metrics["mean_response"] - base.metrics["mean_wait"]
    )
    assert r.metrics["mean_system"] == pytest.approx(
        r.metrics["mean_queue"] + 2 * r.metrics["utilization"]
    )
    assert 0 < r.metrics["utilization"] < 1


def test_single_server_policies_agree():
    def path(p):
        return simulate(
            Scenario(2000, 0, 1, p),
            exponential(0.8),
            exponential(1),
            StreamRNG(seeds_for(987, "main", 2)),
        ).responses

    assert np.array_equal(path("A"), path("B"))
    assert np.array_equal(path("B"), path("C"))


@pytest.mark.parametrize(
    "inputs",
    [
        (5, 5, 1, "A"),
        (5, -1, 1, "B"),
        (10, 1, 0, "A"),
        (4, 0, 2, "X"),
        (float("inf"), 1, 1, "A"),
    ],
)
def test_bad_scenarios(inputs):
    with pytest.raises(ValueError):
        Scenario(*inputs)


def test_errors_for_empty_window_and_bad_clocks():
    with pytest.raises(ValueError, match="No admitted"):
        scripted(Scenario(5, 0, 1, "A"), [5], [])
    with pytest.raises(ValueError, match="advance"):
        scripted(Scenario(5, 0, 1, "A"), [0], [])


def test_reference_rates_and_instability():
    assert mmc(0.8, 1, 1)["mean_response"] == pytest.approx(5)
    assert mmc(0.9, 1, 2)["mean_wait"] == pytest.approx(0.2539184953)
    with pytest.raises(ValueError):
        mmc(2, 1, 2)


def test_mm1_and_light_load():
    for lam, mu in ((0.8, 1.0), (0.1, 10.0)):
        estimates = [
            simulate(
                Scenario(18000, 1800, 1, "A"),
                exponential(lam),
                exponential(mu),
                StreamRNG(seeds_for(39, "validation", r)),
            ).metrics
            for r in range(1, 7)
        ]
        if lam == 0.1:
            assert max(row["mean_wait"] for row in estimates) < 0.05
        else:
            assert np.mean(
                [row["mean_response"] for row in estimates]
            ) == pytest.approx(5, abs=0.45)
