"""FastAPI service: the same v1 schemas as the static API, plus history queries.

  uvicorn solarstorm.api.main:app --port 8000      (docs at /docs)

Deployed like Overhead's API: Docker on Render's free tier (render.yaml). Data source:
Supabase PostgreSQL when DATABASE_URL is set (shared with Overhead, `solarstorm`
schema); otherwise the SQLite snapshot the hourly pipeline commits to the `data` branch.
The static API on GitHub Pages stays the always-on primary (Render's free tier sleeps).
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from ..config import settings
from ..physics import kp_to_ap
from ..pipeline.store import Store
from .schemas import DragInputs, FlareForecast, StormForecast

STORE_URL = "https://raw.githubusercontent.com/divensiyal/solarstorm/data/solarstorm.sqlite"
CACHE = Path("/tmp/solarstorm.sqlite")
_state = {"store_at": 0.0, "json": {}, "json_at": {}}

app = FastAPI(title="Solarstorm API", version="1.0",
              description="Geomagnetic storm and solar flare forecasts, drag-model inputs and verification. "
                          "Static mirror: https://divensiyal.github.io/solarstorm/api/v1/index.json")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


_pg: dict = {}


def _store() -> Store:
    if settings.database_url:
        if "store" not in _pg:
            _pg["store"] = Store(settings.database_url)
        return _pg["store"]
    if time.time() - _state["store_at"] > 600 or not CACHE.exists():
        try:
            r = httpx.get(STORE_URL, timeout=60, follow_redirects=True)
            r.raise_for_status()
            CACHE.write_bytes(r.content)
            _state["store_at"] = time.time()
        except Exception as exc:  # noqa: BLE001
            if not CACHE.exists():
                raise HTTPException(503, f"store unavailable: {exc}") from exc
    return Store(CACHE)


def _latest(name: str) -> dict:
    if time.time() - _state["json_at"].get(name, 0) > 300:
        r = httpx.get(f"{settings.site_url}/api/v1/{name}", timeout=30)
        r.raise_for_status()
        _state["json"][name], _state["json_at"][name] = r.json(), time.time()
    return _state["json"][name]


@app.get("/api/health")
@app.get("/health")
def health():
    return {"api": "ok", "store": "postgres" if settings.database_url else "sqlite-snapshot", "pipeline": _latest("health.json")}


@app.get("/v1/storm/latest", response_model=StormForecast)
def storm_latest():
    return _latest("storm/latest.json")


@app.get("/v1/flare/latest", response_model=FlareForecast)
def flare_latest():
    return _latest("flare/latest.json")


@app.get("/v1/drag/latest", response_model=DragInputs)
def drag_latest():
    return _latest("drag/latest.json")


@app.get("/v1/storm/history")
def storm_history(start: datetime = Query(..., description="ISO time, UTC"), end: datetime | None = None,
                  source: str = Query("solarstorm", pattern="^(solarstorm|noaa)$")):
    """All forecasts issued in [start, end] (max 31 days)."""
    s = pd.Timestamp(start, tz="UTC") if start.tzinfo is None else pd.Timestamp(start)
    e = pd.Timestamp(end or pd.Timestamp.now("UTC"))
    e = e.tz_localize("UTC") if e.tzinfo is None else e
    if e - s > pd.Timedelta(days=31):
        raise HTTPException(400, "window too large (max 31 days)")
    df = _store().read("SELECT * FROM storm_forecasts WHERE source = ? AND issue_time BETWEEN ? AND ? ORDER BY issue_time",
                       (source, s.strftime("%Y-%m-%dT%H:%M:%SZ"), e.strftime("%Y-%m-%dT%H:%M:%SZ")))
    return df.where(pd.notna(df), None).to_dict("records")


@app.get("/v1/kp/observed")
def kp_observed(start: datetime, end: datetime | None = None):
    """Observed 3-hour Kp and ap between start and end — e.g. to propagate an orbit through a past window."""
    s = pd.Timestamp(start).tz_localize("UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start)
    e = pd.Timestamp(end or pd.Timestamp.now("UTC"))
    e = e.tz_localize("UTC") if e.tzinfo is None else e
    df = _store().read("SELECT time, kp, status FROM kp WHERE time BETWEEN ? AND ? ORDER BY time",
                       (s.strftime("%Y-%m-%dT%H:%M:%SZ"), e.strftime("%Y-%m-%dT%H:%M:%SZ")))
    df["ap"] = kp_to_ap(df["kp"].astype(float))
    return df.to_dict("records")


@app.get("/v1/scorecard")
def scorecard():
    return _latest("scorecard.json")
