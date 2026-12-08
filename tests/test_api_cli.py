"""HTTP API and command line (no data needed)."""
from __future__ import annotations

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mwf.api import app  # noqa: E402

client = TestClient(app)


def test_health_and_gp_fit():
    assert client.get("/health").json()["status"] == "ok"
    x = np.linspace(0, 4, 30)
    y = np.sin(2 * x)
    r = client.post("/api/gp/fit", json={"x": x.tolist(), "y": y.tolist(), "x_new": [1.0, 2.0, 5.0], "kernel": "rbf"})
    assert r.status_code == 200
    body = r.json()
    assert abs(body["mean"][0] - np.sin(2.0)) < 0.05
    assert body["std_f"][2] > body["std_f"][0]          # uncertainty grows outside the data
    assert client.post("/api/gp/fit", json={"x": [1, 2, 3], "y": [1, 2], "x_new": [1]}).status_code in (400, 422)
    assert client.post("/api/gp/fit", json={"x": [1, 2, 3], "y": [1, 2, 3], "x_new": [1], "kernel": "nope"}).status_code == 400


def test_conformal_endpoint():
    r = client.post("/api/conformal/interval", json={"residuals": list(range(1, 20)), "yhat": 0.0, "alpha": 0.1}).json()
    assert r["upper"] == 18.0 and r["lower"] == -18.0


def test_cli_serve_starts_uvicorn_with_the_app(monkeypatch):
    uvicorn = pytest.importorskip("uvicorn")
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: seen.update(app=app, host=host, port=port))
    from mwf.cli import main
    main(["serve", "--port", "8899"])
    assert seen == {"app": "mwf.api:app", "host": "127.0.0.1", "port": 8899}


def test_cli_demo_runs(capsys):
    from mwf.cli import main
    main(["demo", "--days", "1800"])
    out = capsys.readouterr().out
    assert "SYN_GARCH-rv-h5" in out and "SYN_OU-chg-h5" in out
