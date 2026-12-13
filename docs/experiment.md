# Experiment guide

## Inputs and settings

[config.json](../config.json) is read-only during execution. Relative data paths resolve beside the selected configuration. The output directory is relative to the shell unless omitted, in which case the project uses [results/](../results/). Files are staged in a temporary directory before the completed analysis replaces matching output names. Use a fresh output directory for each exploratory design.

| Setting | Default | Meaning |
|---|---:|---|
| `seed` | 20260221 | Nonzero Park–Miller state below 2,147,483,647 |
| `bootstrap_samples` | 1,999 | Parametric resamples per family. Sample size times the number of resamples must fit in one million draws. |
| `model.servers` | 2 | Identical parallel servers |
| `model.target_rho` | 0.85 | Offered load in the open interval (0, 1) |
| `model.assignment` | round_robin | Routing in B. Also accepts `random`. |
| `model.priority_probability` | 0.30 | Probability of high priority in D. Both classes must be represented in each run. |
| `model.sla_threshold` | 8 | Response target. A response equal to eight meets it. |
| `experiment.horizon`, `warmup` | 20,000 / 2,000 | Stop measuring arrivals at the horizon. Include arrivals exactly at warm-up. |
| `experiment.replications` | 30 | Main replication count, from 2 to 49. Block 50 is reserved for batch means. |
| `experiment.diagnostic_horizon`, `batch_size` | 500,000 / 5,000 | Separate long run of policy A and number of responses per complete batch |
| `experiment.relative_halfwidth` | 0.05 | Precision check for the mean response. This does not trigger sequential stopping. |
| `sensitivity.loads`, `servers` | 0.50, 0.70, 0.85, 0.95 / 1, 2, 4 | Grid for A and B. Capacity per server equals arrival rate divided by server count and load. |
| `sensitivity.replications` | 12 | Replications per grid point and alternative arrival model |
| `validation.horizon`, `warmup`, `replications` | 50,000 / 5,000 / 20 | Reference queues and variance experiments |

The validation and sensitivity counts each support 2–50 replications. Small runs can have empty cohorts or too few batches. Stream exhaustion raises an error. For another design, copy the JSON file beside the original, edit the settings and use a separate output directory. The report, README and reference-data tests describe the supplied configuration.

The input loader accepts a two-column CSV with the exact header `Index,Interarrival_Time`, sequential indices starting at one, and at least 60 finite positive observations with nonzero dispersion. The minimum allows five expected observations per Pearson cell. The [input model](../src/fitting.py) fits four distributions anew. It selects the smallest empirical KS distance. The bootstrap recomputes parameter estimates and both test statistics for every sample. Gamma and Weibull are compared separately because their empirical distances are very close.

## Engine and random streams

The [calendar](../src/simulator.py) holds one future arrival and at most one scheduled departure per busy server. A completion wins an exact tie with an arrival. Server index orders simultaneous departures. Queue contents use double-ended queues. The trace records the state after all immediate assignments for one event. The server column is zero-based. A blank server indicates an unassigned arrival or a loss. The started column names any request entering service at that instant. Vertical bars separate server states or queue sizes. The waiting count excludes busy servers.

For an arrival at time a, the program samples its own work requirement before any admission decision. Reusing the same stream blocks across policies pairs the workloads by request. The priority case maintains background arrivals beyond the horizon because they can overtake waiting ordinary customers. The simulator follows admitted jobs to completion, sorts measured outcomes by arrival number and clips occupancy integrals to the observation window. Memory use grows with the retained responses for percentile and autocorrelation estimates.

[seeds.csv](../results/seeds.csv) lists initial states. Each row reserves arrival, service and routing blocks in that order. The generator skips directly to the start of a block using modular powers. Group order and block sizes are part of the reproducibility contract in [rng.py](../src/rng.py).

| Group | Allocation |
|---|---|
| main | Same replication index across A–D. Index 50 is the long pooled run. |
| sweep | Same blocks across loads and server counts. Different variate transforms can consume different numbers of uniforms. |
| validation | Shared across analytical cases. The M/M/1 path is also the first ordinary path in the variance experiment. |
| comparison and pilot | Second ordinary path and independent calibration paths for the control coefficient |
| diagnostics | Arrival block 1 for generator tests, 2–8 for the variate examples. Service blocks support the stratified integral. |
| fit | Arrival blocks 1–4 for exponential, Weibull, Gamma and lognormal bootstraps |

A stream stops after one million draws. The 1,050 reserved blocks fit within half of the 2,147,483,646-state cycle. The antithetic transform uses the complementary half. The generator is deterministic and these design choices do not establish mathematical independence.

## Results

| Files under [results/](../results/) | Interpretation |
|---|---|
| [run.json](../results/run.json), [model.json](../results/model.json) | Settings, input digest and derived rates |
| [distribution_fit.json](../results/distribution_fit.json) | Summary, estimates, calibrated tests, likelihood and information criteria |
| [rng_tests.json](../results/rng_tests.json), [manual_samples.json](../results/manual_samples.json) | Uniform diagnostics, replay and full-precision transformation examples |
| [trace.csv](../results/trace.csv) | First 350 arrival and departure events in A, replication 1 |
| [statistics.csv](../results/statistics.csv), [replication_metrics.csv](../results/replication_metrics.csv) | Equal-weight means and individual runs. The suffix `_hw` denotes a 95% half-width. Rates are fractions. |
| [priority.csv](../results/priority.csv), [priority_replications.csv](../results/priority_replications.csv) | Conditional outcomes by class in D |
| [paired.json](../results/paired.json) | A minus the comparison policy. Missing test statistics indicate constant differences. |
| [batch_means.json](../results/batch_means.json), [warmup.json](../results/warmup.json) | Autocorrelations, complete batch means, smoothed queue averages and initialization checks |
| [sensitivity.csv](../results/sensitivity.csv), [input_sensitivity.csv](../results/input_sensitivity.csv) | Server and load grid, followed by distribution robustness |
| [validation_results.json](../results/validation_results.json), [variance_reduction.json](../results/variance_reduction.json) | Analytical benchmarks and estimator comparisons |

Additional files ending in `_replications.csv` provide the corresponding run-level observations. The standard intervals are marginal Student intervals. They omit input-estimation uncertainty. The stability argument for the unlimited queues assumes offered load below one. The finite-buffer reference uses a total capacity of five jobs including service.

## Report build

The report uses XeLaTeX, the standard 11-point article class and the original A4 one-inch layout. Install a TeX distribution with XeLaTeX, Latin Modern, latexmk and the LaTeX packages named in [report.tex](../report/report.tex). On Debian the relevant bundles include `texlive-xetex`, `texlive-latex-extra`, `texlive-science`, `texlive-pictures`, `lmodern` and `latexmk`.

Run these commands from the root after a reference simulation.

```bash
python scripts/tables.py
python scripts/tables.py --check
cd report
latexmk -xelatex -halt-on-error -interaction=nonstopmode report.tex
latexmk -c report.tex
cd ..
```

All twelve table bodies are generated from saved CSV or JSON. Figures come from [plots.py](../src/plots.py) except for the inline TikZ diagrams and the M/M/1 PGFPlots chart. Listings read the source files directly. The narrative, chart coordinates and source line ranges are tied to the reference experiment. Review them when changing the model or reorganizing code.
