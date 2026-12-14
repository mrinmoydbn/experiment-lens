"""Measure Experiment Lens core services with local synthetic inputs."""

import argparse
import json
import platform
import sys
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiment_lens.causal import run_did_analysis
from experiment_lens.datasets import load_preset
from experiment_lens.decision import run_experiment
from experiment_lens.schemas import ABOptions
from experiment_lens.sequential import run_sequential_analysis
from experiment_lens.stats_core import plan_sample_size


def measure(operation: Callable[[], object], iterations: int) -> dict[str, float]:
    operation()  # Warm library paths and any caches before measuring.
    durations = []
    for _ in range(iterations):
        start = perf_counter_ns()
        operation()
        durations.append(perf_counter_ns() - start)

    # Use a separate run so tracing overhead stays out of the latency measurements.
    tracemalloc.start()
    try:
        operation()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return {
        "p50_ms": median(durations) / 1_000_000,
        "p95_ms": quantiles(durations, n=100, method="inclusive")[94] / 1_000_000,
        "peak_python_mib": peak / 2**20,
        "operations_per_second": iterations * 1_000_000_000 / sum(durations),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use three timed calls per operation.")
    args = parser.parse_args()
    iterations = 3 if args.smoke else 30

    checkout = load_preset("checkout_conversion_win")
    peeking = load_preset("peeking_false_alarm")
    panel = load_preset("regional_policy_did")
    ab_options = ABOptions(
        primary={"column": "revenue"},
        covariate_col="pre_spend",
        secondary=[{"column": "converted", "kind": "binary"}],
        guardrails=[{"column": "latency_ms", "higher_is_better": False}],
    )
    increments = peeking["increment"].to_numpy()
    information = peeking["information"].to_numpy()
    workloads = {
        "power": lambda: plan_sample_size(kind="binary", baseline=0.2, mde=0.02),
        "ab_cuped": lambda: run_experiment(checkout, ab_options),
        "sequential": lambda: run_sequential_analysis(increments, information),
        "did": lambda: run_did_analysis(panel),
    }
    print(json.dumps({
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "iterations_per_operation": iterations,
        "operations": {name: measure(operation, iterations) for name, operation in workloads.items()},
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
