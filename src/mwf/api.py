"""Optional local HTTP API (FastAPI): `mwf serve` -> http://127.0.0.1:8852/docs

Endpoints
  GET  /health                       liveness
  GET  /api/meta                     project metadata (version, tasks, models, stages)
  GET  /api/metrics?stage=test       scored results (results/metrics/<stage>_main.csv)
  GET  /api/hypotheses               pre-registered holdout results
  POST /api/gp/fit                   fit a GP on posted (x, y) and return the predictive distribution
  POST /api/conformal/interval       split-conformal interval from posted residuals

Read-only over files the pipeline wrote; the GP endpoint runs the from-scratch engine. Install with
`pip install -e ".[api]"`. Nothing here needs network access or licensed data.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np
import pandas as pd

from . import MODEL_VERSION
from .conformal import conformal_quantile
from .gp import GaussianProcessRegressor
from .kernels import make_kernel
from .walkforward import RESULTS

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as e:  # pragma: no cover - optional dependency
    raise ImportError("install the api extra: pip install -e '.[api]'") from e


class GPRequest(BaseModel):
    x: list[float] = Field(..., min_length=3, max_length=2000)
    y: list[float] = Field(..., min_length=3, max_length=2000)
    x_new: list[float] = Field(..., min_length=1, max_length=2000)
    kernel: str = "matern32"
    length_scale: float = 1.0
    noise_variance: float = 0.1
    optimize: bool = True


class ConformalRequest(BaseModel):
    residuals: list[float] = Field(..., min_length=2)
    yhat: float
    alpha: float = Field(0.1, gt=0, lt=1)
    scale: Optional[float] = None


app = FastAPI(title="Market Weather Forecast API", version=MODEL_VERSION)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/api/meta")
def meta() -> dict:
    p = RESULTS.parent / "web" / "data" / "meta.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"project": "market-weather-forecast", "model_version": MODEL_VERSION}


@app.get("/api/metrics")
def metrics(stage: str = "test") -> dict:
    if stage not in ("dev", "test", "hist"):
        raise HTTPException(400, "stage must be dev, test or hist")
    p = RESULTS / "metrics" / f"{stage}_main.csv"
    if not p.exists():
        raise HTTPException(404, f"{p.name} not found: run scripts/evaluate_stage.py --stage {stage}")
    df = pd.read_csv(p)
    return {"stage": stage, "rows": json.loads(df.to_json(orient="records"))}


@app.get("/api/hypotheses")
def hypotheses() -> dict:
    p = RESULTS / "hypotheses" / "holdout_results.json"
    if not p.exists():
        raise HTTPException(404, "holdout results not found: run scripts/run_hypotheses.py")
    return json.loads(p.read_text(encoding="utf-8"))


@app.post("/api/gp/fit")
def gp_fit(req: GPRequest) -> dict:
    if len(req.x) != len(req.y):
        raise HTTPException(400, "x and y must have the same length")
    x, y = np.asarray(req.x, float), np.asarray(req.y, float)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise HTTPException(400, "x and y must be finite")
    try:
        k = make_kernel(req.kernel, 1, length_scale=req.length_scale)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    gp = GaussianProcessRegressor(k, noise_variance=req.noise_variance, n_restarts=1 if req.optimize else 0,
                                  random_state=0).fit(x[:, None], y, optimize=req.optimize)
    xn = np.asarray(req.x_new, float)[:, None]
    mean, sd_f = gp.predict(xn, return_std=True)
    _, sd_y = gp.predict(xn, return_std=True, include_noise=True)
    return {"mean": mean.tolist(), "std_f": sd_f.tolist(), "std_y": sd_y.tolist(), "model": gp.summary()}


@app.post("/api/conformal/interval")
def conformal_interval(req: ConformalRequest) -> dict:
    r = np.abs(np.asarray(req.residuals, float))
    q = conformal_quantile(r, req.alpha)
    w = q * (req.scale if req.scale else 1.0)
    return {"lower": req.yhat - w, "upper": req.yhat + w, "quantile": q, "n_calibration": int(r.size),
            "guarantee": f">= {1 - req.alpha:.3f} marginal coverage if the residuals are exchangeable"}
