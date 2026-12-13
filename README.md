# Discrete-event simulation of a multi-server queue

How much delay can two servers avoid by sharing a queue? This Python study compares four routing rules under the same arrival and service workloads. A small event engine schedules arrivals and completions, with no simulation framework.

[Read the report](report/report.pdf) · [Inspect the experiment](config.json) · [View the replication data](results/replication_metrics.csv) · [Check the benchmarks](docs/validation.md)

![Mean and 99th-percentile response times with 95% confidence intervals for the four policies](results/figures/policy_response.png)

## Findings

At 85% offered load, **pooling reduced mean response time by 30.0% relative to round robin**. The paired reduction was 2.599 time units, with a 95% confidence interval of 2.478 to 2.720. Both policies used approximately 85% of available server time.

| Policy | Mean response ± 95% half-width | 95th percentile | 99th percentile | Over 8 units |
|---|---:|---:|---:|---:|
| A · Pooled FCFS | 6.071 ± 0.190 | 17.44 | 27.09 | 26.54% |
| B · Round robin | 8.670 ± 0.267 | 26.08 | 39.35 | 39.76% |
| C · Join the shortest line | 6.417 ± 0.188 | 18.67 | 28.83 | 28.84% |
| D · Non-preemptive priority | 6.073 ± 0.187 | 20.33 | 33.83 | 24.24% |

Priority service cut the overall violation rate by 2.30 percentage points relative to pooled FCFS, but it increased the 99th percentile by 6.74 time units. The [class breakdown](results/priority.csv) shows why the choice matters. Only 2.70% of high-priority requests missed the target, compared with 33.53% of ordinary requests.

The estimates average 30 replication statistics, including within-run percentiles. Time units are unspecified in the input. The [paired intervals](results/paired.json) quantify simulation uncertainty under the chosen model.

## Reproduce the study

Use Python 3.12 from the repository root. The locked environment includes NumPy, SciPy, pandas, Matplotlib, Pillow and pytest. [Direct dependencies](requirements.txt) are also listed separately.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pytest -q
python -m src.main --output build/replay
python scripts/compare.py build/replay
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`. Full runs took about 90 seconds on Linux. Exact file comparison is strict. Platforms, numerical libraries and font rendering can affect the final bytes.

To regenerate the reference outputs in place, run `python -m src.main`. For a different experiment, copy [config.json](config.json) alongside the original, edit the copy, and pass `--config study.json --output build/study`. The input path is relative to the configuration file. Keep exploratory runs separate from the report. See the [experiment guide](docs/experiment.md) for settings, stream allocation and output definitions.

## How it works

1. Fit exponential, Weibull, Gamma and lognormal models to [250 observed interarrival times](data/DS07.csv). Compare empirical distances and refit each model in 1,999 bootstrap samples. Weibull has the smallest KS distance. Gamma gives a similar result in the [alternative input study](results/input_sensitivity.csv).
2. Generate renewal arrival gaps and exponential work requirements with separate Park–Miller streams. For each replication, reuse each job's inputs across policies. The event calendar uses a departure heap and a single pending arrival.
3. Observe arrivals from time 2,000 up to 20,000, follow them to completion, and integrate queue length and server occupancy over that same window. Compare replication means using paired Student tests.
4. Check analytical queues, initialization, batch means, capacity constraints and [load sensitivity](results/figures/sensitivity.pdf). The server sweep shares a fixed aggregate rate across servers at each load.

## Repository guide

| Path | Contents |
|---|---|
| [src/](src/) | Event engine, distributions, random streams, model fitting, experiments, inference, plots and CLI |
| [data/](data/) | DS07 and its provenance |
| [results/](results/) | Trace, replication metrics, figures, diagnostics, seed ledger and settings |
| [report/](report/) | XeLaTeX source, numerical tables and compiled PDF |
| [scripts/](scripts/) | Output comparison and table generation |
| [tests/](tests/) | Deterministic paths, distribution checks, analytical checks and result reconciliation |
| [optional/](optional/) | Streamlit explorer and event animation |
| [docs/](docs/) | Experiment design and validation record |

## Build the report

Use XeLaTeX and latexmk with the packages listed in the [build notes](docs/experiment.md#report-build). The included tables and figures allow a build without rerunning the simulation.

```bash
python scripts/tables.py --check
cd report
latexmk -xelatex -halt-on-error -interaction=nonstopmode report.tex
cd ..
```

After regenerating the reference results, `python scripts/tables.py` populates all twelve tables. Review the interpretation and the validation chart before using the report for a different configuration.

## Explore the trace

```bash
python optional/animate.py --events 80
python -m pip install -r optional/requirements.txt
python -m streamlit run optional/dashboard.py
```

The first command writes `build/queue.gif`. The dashboard reads the saved results. It has no role in the simulation.

## Credits and references

Amir Mohammad Aghabozorgi · Computer Simulation, Sharif University of Technology · Instructor Dr. Hossein Peyvandi.

The [data notes](data/README.md) credit the course team. The [report](report/report.pdf) cites the generator, sampling methods, fitted-model diagnostics and queueing formulas.
