# Validation record

The reference run uses CPython 3.12.16 on Debian 13, Linux x86-64, with the [locked packages](../requirements-lock.txt). The [run manifest](../results/run.json) contains the scenario and data checksum. The master seed is 20260221. The application uses CPU execution.

## Checks performed

| Check | Outcome |
|---|---|
| Clean environment | Installed the declared packages in a new virtual environment. `python -m pip check` found no broken dependencies. |
| Automated tests | 55 passed. The suite includes deterministic event schedules, inverse CDF checks, fixed-seed sampling checks, analytical queues and reconciliation of the saved results. |
| End-to-end reproduction | Two full runs took 88.2 and 90.0 seconds. A further replay after installing the optional dashboard took 86.2 seconds. All 33 generated result files matched byte for byte between these runs. |
| Main experiment | 120 replication records. Arrival cohorts match across A–D and the relative half-width of every policy mean is below 5%. |
| Sensitivity | 288 load-grid runs and 96 input-model runs. A and B give identical results with one server. |
| Reference cases | 140 replications over seven cases. All 30 analytical targets fall within their individual 95% intervals. |
| Optional tools | Streamlit AppTest exercised all four policies and the server selector. The GIF exporter rendered an 80-frame trace. |
| Report | XeLaTeX via latexmk, 20 A4 pages. All 12 table bodies match saved outputs. All 120 main replications appear in the appendix. |

## Analytical checks

| Queue | Quantity | Theory | Estimate | 95% interval |
|---|---|---:|---:|---:|
| M/M/1, arrival rate 0.8, service rate 1 | Response | 5.0000 | 4.9802 | 4.8384–5.1221 |
| M/M/2, arrival rate 0.9, service rate 1 per server | Response | 1.2539 | 1.2519 | 1.2463–1.2575 |
| M/G/1, Gamma service with mean 1 | Response | 4.0000 | 4.0117 | 3.9396–4.0838 |
| M/M/1/5, offered load 0.8 | Loss fraction | 0.08882 | 0.08813 | 0.08651–0.08975 |

Additional cases cover light load (0.01), heavy load (0.95), and two half-speed servers with aggregate rate one. [All estimates and signed errors](../results/validation_results.json) are available with their [individual replications](../results/validation_replications.csv).

These intervals are correlated across scenarios and metrics. Coverage of the analytical targets is a consistency check. It cannot certify independence of random streams, rule out every implementation error or validate assumptions about an external system.

## Independent reconciliation

The tests use SciPy's paired test and confidence intervals on the saved replication records. They also recompute each summary mean and half-width, class-weighted outcomes, trace counts, reference errors and the input checksum. The comparison script hashes the contents and relative paths of both result directories.

```bash
python -m pytest -q
python -m src.main --output build/replay
python scripts/compare.py build/replay
python scripts/tables.py --check
```

The reproducibility claim is limited to the tested environment. A different numerical backend or font library may produce small floating-point or rendering differences. The compiled report is outside the results comparison because PDF metadata can change between builds.
