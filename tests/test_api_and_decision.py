import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from experiment_lens.api import create_app
from experiment_lens.datasets import load_preset
from experiment_lens.decision import run_experiment
from experiment_lens.schemas import ABOptions, Verdict


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "audit.sqlite3")) as test_client:
        yield test_client


def test_health_presets_and_power(client):
    assert client.get("/health").json() == {"status": "ok"}
    presets = client.get("/presets")
    assert presets.status_code == 200 and len(presets.json()) == 4
    rows = client.get("/presets/peeking_false_alarm").json()
    assert [row["day"] for row in rows] == [1, 2, 3, 4, 5]
    assert client.get("/presets/unknown").status_code == 404
    result = client.post("/power", json={"kind": "binary", "baseline": 0.2, "mde": 0.02})
    assert result.status_code == 200 and result.json()["control_n"] > 100
    assert client.get("/history").json() == []


def test_ab_route_and_srm_gate_persist_across_instances(tmp_path):
    database = tmp_path / "audit.sqlite3"
    with TestClient(create_app(database)) as client:
        checkout = load_preset("checkout_conversion_win")
        response = client.post("/analyze/ab", json={
            "rows": checkout.to_dict("records"), "primary": {"column": "revenue"},
            "covariate_col": "pre_spend", "secondary": [{"column": "converted", "kind": "binary"}],
            "guardrails": [{"column": "latency_ms", "higher_is_better": False}],
        })
        assert response.status_code == 200
        win = response.json()
        assert win["verdict"] == "SHIP" and win["cuped"]["variance_reduction_pct"] > 30
        broken = load_preset("broken_randomization_srm")
        # Omit the primary outcome to verify the SRM gate runs before metric analysis.
        response = client.post("/analyze/ab", json={
            "rows": broken[["variant"]].to_dict("records"), "primary": {"column": "converted"},
        })
        assert response.status_code == 200
        invalid = response.json()
        assert invalid["verdict"] == "INVALID_SRM" and invalid["srm"]["flagged"]
        assert invalid["primary"] is None and invalid["metrics"] == []
    with TestClient(create_app(database)) as reopened:
        records = reopened.get("/history").json()
        assert [entry["result"]["verdict"] for entry in records] == ["INVALID_SRM", "SHIP"]
        assert {entry["kind"] for entry in records} == {"ab"}
        assert records[0]["id"] > records[1]["id"]
        assert reopened.get("/history?limit=1&offset=1").json() == records[1:]


def test_sequential_and_did_routes(client):
    path = load_preset("peeking_false_alarm")
    sequential = client.post("/analyze/sequential", json={
        "increments": path["increment"].tolist(), "information": path["information"].tolist(),
    })
    assert sequential.status_code == 200
    assert sequential.json()["naive_stop"] == 4 and sequential.json()["sequential_stop"] is None
    panel = load_preset("regional_policy_did")
    did = client.post("/analyze/did", json={"rows": panel.to_dict("records")})
    assert did.status_code == 200 and did.json()["effect"]["lift"] == pytest.approx(3.5, abs=0.5)
    assert [entry["kind"] for entry in client.get("/history").json()] == ["did", "sequential"]


def test_input_errors_return_422_and_do_not_write_audit(client):
    assert client.post("/power", json={"kind": "binary", "baseline": 0.98, "mde": 0.1}).status_code == 422
    assert client.post("/analyze/did", json={"rows": [{"unit": 1}]}).status_code == 422
    assert client.post("/analyze/ab", json={"rows": [], "primary": {"column": "x"}}).status_code == 422
    assert client.post("/analyze/sequential", json={"increments": [1, 2], "information": [1]}).status_code == 422
    assert client.post("/analyze/sequential", content='{"increments":[NaN],"information":[1]}',
                       headers={"Content-Type": "application/json"}).status_code == 422
    assert client.get("/history?limit=0").status_code == 422
    assert client.get("/history").json() == []


def test_guardrail_degradation_overrides_primary_improvement():
    values = np.tile(np.linspace(10, 20, 100), 2)
    treated = np.repeat([False, True], 100)
    frame = pd.DataFrame({"variant": np.where(treated, "treatment", "control"),
                          "value": values + 3 * treated, "latency": values + 2 * treated,
                          "secondary": values})
    result = run_experiment(frame, ABOptions(primary={"column": "value"},
                            secondary=[{"column": "secondary"}],
                            guardrails=[{"column": "latency", "higher_is_better": False}]))
    assert result.verdict is Verdict.ROLLBACK and "latency" in result.rationale
    secondary, guardrail = result.metrics
    assert secondary.adjusted_p_value == 1
    assert guardrail.degraded and guardrail.adjusted_p_value == pytest.approx(guardrail.estimate.p_value * 2)


@pytest.mark.parametrize("delta,verdict", [(0, Verdict.HOLD), (-4, Verdict.SHIP), (4, Verdict.ROLLBACK)])
def test_primary_metric_respects_direction(delta, verdict):
    treated = np.repeat([False, True], 100)
    frame = pd.DataFrame({"variant": np.where(treated, "treatment", "control"),
                          "time": np.tile(np.arange(100) / 10, 2) + delta * treated})
    spec = ABOptions(primary={"column": "time", "higher_is_better": False})
    assert run_experiment(frame, spec).verdict is verdict
