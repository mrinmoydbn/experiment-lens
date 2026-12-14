"""FastAPI entry point for the local analysis services."""

import os
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from experiment_lens.causal import run_did_analysis
from experiment_lens.datasets import PRESETS, load_preset
from experiment_lens.decision import run_experiment
from experiment_lens.schemas import (
    ABRequest, AuditRecord, DecisionResult, DiDRequest, DiDResult, PowerRequest, PowerResult,
    Row, SequentialRequest, SequentialResult,
)
from experiment_lens.sequential import run_sequential_analysis
from experiment_lens.stats_core import plan_sample_size
from experiment_lens.storage import AuditStore


def create_app(db_path: str | Path | None = None) -> FastAPI:
    audit = AuditStore(db_path or os.environ.get("EXPERIMENT_LENS_DB", "experiment_lens.sqlite3"))
    app = FastAPI(title="Experiment Lens", version="0.1.0")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.exception_handler(ValueError)
    @app.exception_handler(OverflowError)
    async def invalid_analysis(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/presets")
    def presets() -> list[str]:
        return list(PRESETS)

    @app.get("/presets/{name}")
    def preset(name: str) -> list[Row]:
        if name not in PRESETS:
            raise HTTPException(status_code=404, detail=f"Unknown preset: {name}")
        return load_preset(name).to_dict(orient="records")

    @app.post("/power")
    def power(spec: PowerRequest) -> PowerResult:
        return plan_sample_size(**spec.model_dump())

    @app.post("/analyze/ab")
    def ab(spec: ABRequest) -> DecisionResult:
        result = run_experiment(pd.DataFrame.from_records(spec.rows), spec)
        audit.record("ab", result)
        return result

    @app.post("/analyze/sequential")
    def sequential(spec: SequentialRequest) -> SequentialResult:
        result = run_sequential_analysis(**spec.model_dump())
        audit.record("sequential", result)
        return result

    @app.post("/analyze/did")
    def did(spec: DiDRequest) -> DiDResult:
        result = run_did_analysis(pd.DataFrame.from_records(spec.rows), **spec.model_dump(exclude={"rows"}))
        audit.record("did", result)
        return result

    @app.get("/history")
    def history(limit: Annotated[int, Query(ge=1, le=100)] = 20,
                offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0) -> list[AuditRecord]:
        return audit.history(limit, offset)

    return app


app = create_app()
