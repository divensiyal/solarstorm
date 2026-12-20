"""End-to-end pipeline run on captured real payloads (no network)."""

import json
from pathlib import Path

import pandas as pd

from solarstorm.pipeline import run_hourly

FX = Path(__file__).parent / "fixtures"


def fake_fetch_all():
    raw = {}
    names = {"mag": "rtsw_mag_1m.json", "wind": "rtsw_wind_1m.json", "ephem": "rtsw_ephemerides_1h.json",
             "kp": "noaa-planetary-k-index.json", "kp_fc": "noaa-planetary-k-index-forecast.json",
             "kp_1m": "planetary_k_index_1m.json", "xrays": "xrays-1-day.json", "flares": "xray-flares-7-day.json",
             "protons": "integral-protons-1-day.json", "f107": "f107_cm_flux.json",
             "solar_prob": "solar_probabilities.json", "scales": "noaa-scales.json",
             "ovation": "ovation_aurora_latest.json", "forecast45": "45-day-forecast.json", "dst": "kyoto-dst.json",
             "dsd": "daily-solar-indices.txt", "srs": "srs.txt", "geomag_fc": "3-day-geomag-forecast.txt",
             "three_day": "3-day-forecast.txt"}
    for k, f in names.items():
        txt = (FX / f).read_text()
        raw[k] = json.loads(txt) if f.endswith(".json") else txt
    return raw, {}


def test_pipeline_runs_without_models(tmp_path, monkeypatch):
    monkeypatch.setattr(run_hourly, "fetch_all", fake_fetch_all)
    import solarstorm.pipeline.exposure as exposure
    monkeypatch.setattr(exposure, "satellite_exposure", lambda store, **kw: None)  # no CelesTrak in tests
    now = pd.Timestamp("2026-12-19 21:45", tz="UTC")
    health = run_hourly.run(tmp_path / "s.sqlite", tmp_path / "site", tmp_path / "models", None, now=now)
    api = tmp_path / "site" / "api" / "v1"
    for f in ("storm/latest.json", "flare/latest.json", "drag/latest.json", "conditions/latest.json",
              "scorecard.json", "health.json", "index.json"):
        assert (api / f).exists(), f
    storm = json.loads((api / "storm/latest.json").read_text())
    assert storm["status"] == "no-model" and len(storm["horizons"]) == 4
    assert storm["horizons"][3]["noaa_kp_max"] is not None
    cond = json.loads((api / "conditions/latest.json").read_text())
    assert cond["solar_wind"]["source"] == "SOLAR1" and cond["impacts"]["satellites"]["label"]
    drag = json.loads((api / "drag/latest.json").read_text())
    assert any(p["source"] == "observed" for p in drag["kp_3h"]) and any(p["source"] == "noaa" for p in drag["kp_3h"])
    assert health["store_rows"]["sw_hourly"] > 5
