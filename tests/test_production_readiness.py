import json
import math
import subprocess
import sys
from pathlib import Path


def test_benchmark_smoke_returns_numeric_metrics():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "benchmark.py"), "--smoke"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["iterations_per_operation"] == 3
    assert set(report["operations"]) == {"power", "ab_cuped", "sequential", "did"}
    for metrics in report["operations"].values():
        assert set(metrics) == {"p50_ms", "p95_ms", "peak_python_mib", "operations_per_second"}
        assert all(type(value) in (int, float) and math.isfinite(value) for value in metrics.values())
        assert 0 < metrics["p50_ms"] <= metrics["p95_ms"]
        assert metrics["peak_python_mib"] > 0
        assert metrics["operations_per_second"] > 0
