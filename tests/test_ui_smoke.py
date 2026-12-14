import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from experiment_lens.api import create_app
from experiment_lens.ui import _metric_kind, read_csv

ENTRY = Path(__file__).resolve().parents[1] / "src" / "experiment_lens" / "ui.py"


def test_csv_helper_reads_numbers_and_rejects_empty_data():
    frame = read_csv(b"variant,converted\ncontrol,0\ntreatment,1\n")
    assert list(frame.columns) == ["variant", "converted"]
    assert _metric_kind(frame["converted"]) == "binary"
    with pytest.raises(ValueError):
        read_csv(b"variant,converted\n")


def test_streamlit_preset_flows(monkeypatch):
    monkeypatch.delenv("EXPERIMENT_LENS_API_URL", raising=False)
    app = AppTest.from_file(str(ENTRY), default_timeout=30).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Power & Sample Planner", "A/B & CUPED Readout", "Peeking & Sequential Monitor", "Causal DiD Lab",
    ]
    assert any("SHIP" in item.value for item in app.success)
    assert any("Naive first crossing" == item.label and item.value == "Look 4" for item in app.metric)
    charts = [json.loads(item.proto.spec) for item in app.get("plotly_chart")]
    assert len(charts) == 5
    assert [trace["name"] for trace in charts[2]["data"]][0] == "Cumulative z"

    app.radio(key="ab_source").set_value("Broken randomization").run()
    assert not app.exception and any("INVALID_SRM" in item.value for item in app.error)
    app.tabs[3].radio[0].set_value("Diverging pre-trends").run()
    assert not app.exception and any("slopes differ" in item.value for item in app.warning)
    app.tabs[0].radio[0].set_value("continuous").run()
    assert not app.exception and any("Total sample" == item.label for item in app.metric)


def test_streamlit_optional_api_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("EXPERIMENT_LENS_API_URL", "http://testserver")
    client = TestClient(create_app(tmp_path / "streamlit.sqlite3"))

    def forward(url, *, json, timeout):
        assert timeout == 30
        return client.post(url, json=json)

    monkeypatch.setattr("httpx.post", forward)
    app = AppTest.from_file(str(ENTRY), default_timeout=30).run()
    assert not app.exception and not app.error
    assert any("SHIP" in item.value for item in app.success)
    assert [record["kind"] for record in client.get("/history").json()] == ["did", "sequential", "ab"]
    app.run()
    assert len(client.get("/history").json()) == 3
