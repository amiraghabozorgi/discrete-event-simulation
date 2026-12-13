import json

import numpy as np
import pytest
from scipy import stats

from src.fitting import fit, read_data
from src.main import ROOT, validate
from src.statistics import acf, batches, interval, paired


def test_paired_inference():
    a, b = [1, 2, 4, 8], [2, 4, 6, 8]
    d = paired(a, b)
    assert d["p"] == pytest.approx(stats.ttest_rel(a, b).pvalue)
    assert d["mean"] == pytest.approx(-1.25)
    assert paired(a, a)["p"] is None
    with pytest.raises(ValueError):
        paired(a, b[:-1])
    with pytest.raises(ValueError):
        interval([1])


def test_batch_tail_and_degenerate_acf():
    d = batches(np.arange(13), 4)
    assert d["means"] == [1.5, 5.5, 9.5]
    assert d["discarded"] == 1
    assert d["mean"] == 5.5
    with pytest.raises(ValueError):
        batches([1, 2], 4)
    with pytest.raises(ValueError):
        acf([1, 1, 1], 1)


@pytest.mark.parametrize("row", ["1,0", "1,-1", "1,nan", "1,inf", "2,1", "1,1,4"])
def test_malformed_data(tmp_path, row):
    path = tmp_path / "test.csv"
    path.write_text(
        "Index,Interarrival_Time\n"
        + row
        + "\n"
        + "".join(f"{i},{i}\n" for i in range(2, 61))
    )
    with pytest.raises(ValueError):
        read_data(path)


def test_refit_and_replay():
    x = read_data(ROOT / "data/DS07.csv")
    result = fit(x, 123, 5)
    assert result == fit(x, 123, 5)
    assert result["descriptive"]["n"] == 250
    assert result["selected"] == "weibull"
    assert result["candidates"]["gamma"]["aic"] == pytest.approx(526.624, abs=0.002)
    assert result["candidates"]["weibull"]["ks"] == pytest.approx(0.052146, abs=0.00001)
    assert all(1 / 6 <= v["ks_p"] <= 1 for v in result["candidates"].values())


@pytest.mark.parametrize(
    "key,value",
    [
        ("target_rho", 1),
        ("servers", 0),
        ("assignment", "unknown"),
        ("priority_probability", 1),
        ("typo", 1),
    ],
)
def test_bad_configuration(key, value):
    cfg = json.loads((ROOT / "config.json").read_text())
    cfg["model"][key] = value
    with pytest.raises(ValueError):
        validate(cfg)
