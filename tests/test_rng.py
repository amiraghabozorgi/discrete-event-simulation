import math

import numpy as np
import pytest
from scipy import stats

from src.diagnostics import examples, rng_diagnostics
from src.distributions import (
    box_muller,
    inv_exponential,
    inv_triangular,
    inv_weibull,
    poisson,
    sampler,
)
from src.rng import BLOCK, GROUPS, LCG, MODULUS, MULTIPLIER, REPS, StreamRNG, seeds_for


def test_park_miller_reference_and_budget():
    r = LCG(1)
    assert [round(r.rand() * MODULUS) for _ in range(3)] == [
        16807,
        282475249,
        1622650073,
    ]
    r.draws = BLOCK
    with pytest.raises(RuntimeError):
        r.rand()


def test_partitions_and_replay():
    all_seeds = [
        v
        for g in GROUPS
        for r in range(1, REPS + 1)
        for v in seeds_for(1, g, r).values()
    ]
    assert len(set(all_seeds)) == len(all_seeds)
    assert all_seeds[1] == pow(MULTIPLIER, BLOCK, MODULUS)
    assert not set(all_seeds).intersection(MODULUS - s for s in all_seeds)
    states = seeds_for(10, "main", 3)
    a, b, c = StreamRNG(states), StreamRNG(states), StreamRNG(states, True)
    for _ in range(50):
        a.u("routing")
        value = a.u("service")
        assert value == b.u("service")
        assert c.u("service") == 1 - value


@pytest.mark.parametrize("seed", [0, -1, MODULUS, True, 1.1])
def test_invalid_seeds(seed):
    with pytest.raises(ValueError):
        LCG(seed)


def test_generator_checks_preserve_counts():
    d, u = rng_diagnostics(20260221)
    assert abs(u.mean() - 0.5) < 0.01 and d["replay"]
    assert sum(d["grid"]["counts"]) == len(u) // 2
    assert sum(d["poker"]["counts"]) == len(u)
    assert sum(d["gap"]["counts"]) == np.count_nonzero((u >= 0.2) & (u < 0.8)) - 1


@pytest.mark.parametrize("u", [0.0001, 0.1, 0.5, 0.75, 0.99999])
def test_inverse_roundtrips(u):
    assert stats.expon.cdf(inv_exponential(u, 2), scale=0.5) == pytest.approx(u)
    assert stats.weibull_min.cdf(inv_weibull(u, 1.5, 2), 1.5, scale=2) == pytest.approx(
        u
    )
    assert stats.triang.cdf(
        inv_triangular(u, 1, 4, 2), 1 / 3, loc=1, scale=3
    ) == pytest.approx(u)


def test_other_transforms_and_zero_poisson():
    assert box_muller(math.exp(-0.5), 0.25) == pytest.approx((0, 1))
    assert poisson(0, lambda: 0.5) == 0
    assert poisson(3, lambda: 0.5) == 4
    with pytest.raises(ValueError):
        poisson(-1, lambda: 0.5)
    with pytest.raises(ValueError):
        inv_weibull(0.2, 0, 1)
    with pytest.raises(ValueError):
        sampler({"name": "normal"}, lambda: 0.5)
    rng = LCG(17)
    draw = sampler({"name": "gamma", "shape": 0.5, "scale": 2.0}, rng.rand)
    assert np.mean([draw() for _ in range(10000)]) == pytest.approx(1, abs=0.06)


def test_variates_against_theory():
    manual, values = examples(20260221)
    for name, (x, law) in values.items():
        assert x.mean() == pytest.approx(
            law.mean(), abs=5 * law.std() / math.sqrt(len(x))
        )
        assert x[:3].tolist() == [r["x"] for r in manual[name]["examples"]]
