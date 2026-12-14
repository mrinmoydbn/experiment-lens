# Experiment Lens

Experiment Lens is a CPU-only workbench for planning experiments, reading randomized A/B tests, monitoring interim looks, and analyzing regional policy rollouts. It includes four reproducible synthetic datasets and runs with no API keys or external data downloads.

## Run locally on PowerShell

From the repository root, use Python 3.11 or newer. If you already have `.venv`, use the existing environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

**Streamlit workbench** at [localhost:8501](http://localhost:8501)

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/experiment_lens/ui.py
```

**FastAPI** with [interactive API docs](http://127.0.0.1:8000/docs)

```powershell
.\.venv\Scripts\python.exe -m uvicorn experiment_lens.api:app --host 127.0.0.1 --port 8000
```

The Streamlit app calls Python services by default. To route its analyses through FastAPI and save them in the API audit history, start FastAPI first, then open a second PowerShell window in the project directory.

```powershell
$env:EXPERIMENT_LENS_API_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run src/experiment_lens/ui.py
```

For Streamlit Community Cloud, use `src/experiment_lens/ui.py` as the main file. The root `requirements.txt` supplies the dependencies and the default mode runs as one process. [Streamlit dependency discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

## Docker Quickstart

From the repository root, start the services with Docker Compose.

```sh
docker compose up --build
```

Open [Streamlit](http://127.0.0.1:8501) or the [FastAPI docs](http://127.0.0.1:8000/docs). The UI sends analyses to the API, which stores audit records in the `audit-data` volume. Run `docker compose down` to stop both services and retain the audit history.

The Dockerfile and Compose YAML were parsed and checked locally. Docker Desktop was unavailable for an image build or container startup check. [Failure modes and guardrail boundaries](FAILURE_MODES.md)

## Performance & Cost Profile

Measured on Windows x64 with Python 3.14.6 using 30 timed calls per operation after warmup. Reproduce with `python scripts/benchmark.py` from an environment with the project dependencies installed.

| Core operation | p50 (ms) | p95 (ms) | Peak Python memory (MiB) | Operations/sec |
| --- | ---: | ---: | ---: | ---: |
| Binary power planning | 15.631 | 17.798 | 0.030 | 63.37 |
| A/B with CUPED, checkout preset | 4.172 | 5.147 | 0.274 | 234.72 |
| Sequential analysis, peeking preset | 0.162 | 0.234 | 0.012 | 5,852.17 |
| Difference-in-differences, regional policy preset | 5.545 | 6.056 | 0.624 | 180.03 |

The benchmark calls the analysis functions directly with prepared inputs and reuses the sequential boundary cache. Timings exclude input preparation, HTTP, rendering, and audit writes. Peak memory is traced with `tracemalloc` on a separate warm call and covers allocations visible to Python's tracer. All workloads run offline with no metered API or LLM usage. Local compute and hosting costs depend on the environment.

## Workbench

| Tab | What you can do |
| --- | --- |
| Power & Sample Planner | Set the baseline, minimum detectable effect, target power, significance level, and treatment-to-control allocation. View total observations needed across effect sizes. |
| A/B & CUPED Readout | Choose the checkout or broken-randomization preset, or upload a CSV. Review allocation, raw and adjusted confidence intervals, guardrail results, and the release verdict. |
| Peeking & Sequential Monitor | Replay the day-4 false alarm or upload score increments. Compare the naive cutoff with planned O'Brien-Fleming boundaries. |
| Causal DiD Lab | Compare parallel and deliberately divergent pre-trends. Inspect group trajectories, the treatment-effect estimate, and period-specific estimates. |

A/B uploads use one row per independent randomized unit, exactly two variant labels, and numeric outcomes. Choose the primary metric, specify whether higher or lower is desirable, and supply the planned treatment share. Use 0/1 for binary outcomes. Provide CUPED covariates measured before assignment. Sequential CSVs use `increment` and cumulative `information` in look order. An increment is a centered score contribution whose null variance equals the increase in information since the previous look.

## API and audit history

| Route | Input or result |
| --- | --- |
| `GET /health` | Service status |
| `GET /presets` | Available preset names |
| `GET /presets/{name}` | Synthetic data rows |
| `POST /power` | Metric type, baseline, absolute MDE, and planning settings |
| `POST /analyze/ab` | Rows, metric settings, and arm labels |
| `POST /analyze/sequential` | Score increments, cumulative information, and optional planned maximum |
| `POST /analyze/did` | Balanced panel rows and column mappings |
| `GET /history?limit=20&offset=0` | Most recent analysis summaries, newest first |

Audit records contain the generated result, analysis type, ID, and UTC timestamp. Submitted rows are kept out of the database. By default, the API creates `experiment_lens.sqlite3` in its working directory on the first audit or history request. Set `EXPERIMENT_LENS_DB` to use a different file. The API launch command binds to the local machine.

## Architecture and statistical choices

- `schemas.py` holds the typed Pydantic contracts. `datasets.py` generates seeded teaching fixtures. The peeking fixture deliberately illustrates a false alarm. The error-rate tests draw independent, unselected null trials.
- `stats_core.py` uses Pearson chi-square for SRM, a normal approximation for two-sided sample-size planning, a pooled two-proportion z test with Newcombe confidence intervals, and Welch's t test for continuous outcomes. The z test and planner are large-sample approximations. The SRM test requires at least five expected observations per arm. [Newcombe confidence intervals](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.confint_proportions_2indep.html)
- `cuped.py` estimates one pooled covariance divided by pooled covariate variance. Missing or constant covariates fall back to the original estimate on the same rows. `sequential.py` integrates the probability of first crossing to spend the two-sided type I error budget. It assumes independent Gaussian score increments under the null and requires a prespecified maximum for partial runs. Extremely close information times can exceed the numerical resolution. [Lan-DeMets spending function](https://cran.r-project.org/web/packages/gsDesign2/vignettes/gsDesign2.html)
- `causal.py` fits a treated-by-post interaction for a balanced, common-launch panel, with standard errors clustered by unit. With fewer than 20 units overall or fewer than five in either cohort, it labels the HC3 fallback, which does not account for within-unit dependence. The pre-trend test checks a linear slope difference. A low-power pre-check can miss violations. Event-study intervals are pointwise. [Pre-trend diagnostics](https://pubs.aeaweb.org/doi/10.1257/aeri.20210236)
- `decision.py` blocks lift analysis on SRM, checks the preselected primary metric, and applies one Benjamini-Hochberg correction across secondary outcomes and guardrails. BH controls FDR under independence or suitable positive dependence. A harmful primary result or a corrected guardrail degradation triggers `ROLLBACK`. A clear primary improvement with no detected guardrail harm triggers `SHIP`. Inconclusive primary evidence yields `HOLD`. Guardrails use tests of degradation, so an inconclusive guardrail result gives no assurance of non-inferiority. [Benjamini-Hochberg adjustment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html)
- `api.py` and `ui.py` share the core services. `storage.py` owns the SQLite audit records.

## Verify

```powershell
.\.venv\Scripts\python.exe -m pytest -v -rP --cache-clear
```

This runs the seeded calibration tests and prints their measured false-positive rates. Milestone notes and edge cases are in [BUILD_LOG.md](BUILD_LOG.md).
