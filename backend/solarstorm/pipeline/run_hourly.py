"""The hourly pipeline: fetch -> predict -> store -> score -> publish.

  python -m solarstorm.pipeline.run_hourly --store data/store/solarstorm.sqlite --site site

Runs every hour on GitHub Actions (see .github/workflows/hourly.yml). Each stage is
timed and its errors captured, so a broken upstream feed shows up on the dashboard's
health panel instead of silently producing stale forecasts.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from ..config import ROOT, settings
from ..models.bundle import read_registry
from .ingest import fetch_all, ingest, seed_from_dataset
from .predict import load_models, noaa_storm_rows, our_storm_rows, predict_flare, predict_storm
from .publish import publish_all
from .score import live_scorecard
from .store import Store


def _reports() -> dict:
    out = {}
    for fam in ("storm", "flare", "deep"):
        p = ROOT / "reports" / f"{fam}_latest.json"
        if p.exists():
            rep = json.loads(p.read_text())
            if fam == "storm":  # keep the payload light: drop per-bin reliability lists for the API
                for h in rep.get("horizons", {}).values():
                    h.pop("valid", None)
            out[fam] = rep
    return out


def open_store(target: str, snapshot: Path | None = None) -> Store:
    """Postgres if configured (migrating the SQLite snapshot into it the first time), else SQLite."""
    store = Store(target)
    if store.is_pg and snapshot is not None and snapshot.exists() and store.count("storm_forecasts") == 0:
        moved = store.copy_from(Store(snapshot))
        print("migrated SQLite snapshot into PostgreSQL:", moved)
    return store


def run(store_target: str | Path, site_dir: Path, models_dir: Path, seed_dir: Path | None,
        now: pd.Timestamp | None = None, snapshot: Path | None = None):
    t_start = time.time()
    now = now or pd.Timestamp.now("UTC").floor("min")
    issue = now.floor("1h")
    timings, errors = {}, {}
    store = open_store(str(store_target), snapshot)

    t = time.time()
    raw, fetch_errors = fetch_all()
    timings["fetch"] = round(time.time() - t, 1)
    errors.update({f"fetch.{k}": v for k, v in fetch_errors.items()})

    t = time.time()
    if seed_dir:
        seed_from_dataset(store, seed_dir)
    snap, ingest_errors = ingest(store, raw, now, issue)
    errors.update({f"ingest.{k}": v for k, v in ingest_errors.items()})
    timings["ingest"] = round(time.time() - t, 1)

    t = time.time()
    storm_b, flare_b = load_models(models_dir)
    storm_res = predict_storm(store, issue, storm_b)
    storm_res["kind"] = (storm_b.meta.get("kind") if storm_b else None)
    flare_res = predict_flare(store, issue, flare_b)
    timings["predict"] = round(time.time() - t, 1)

    t = time.time()
    store.upsert("storm_forecasts", our_storm_rows(storm_res, issue))
    if snap.get("noaa_kp_fc") is not None:
        store.upsert("storm_forecasts", noaa_storm_rows(snap["noaa_kp_fc"], issue))
    if "pred" in flare_res:
        store.upsert("flare_forecasts", pd.DataFrame([{
            "issue_time": issue, "source": "solarstorm", "model_version": flare_res["version"],
            "p_m": float(flare_res["pred"]["p_m_24h"]), "p_x": float(flare_res["pred"]["p_x_24h"])}]))
    timings["store"] = round(time.time() - t, 1)

    t = time.time()
    try:
        scorecard = live_scorecard(store)
    except Exception as exc:  # noqa: BLE001
        scorecard, errors["score"] = {}, f"{type(exc).__name__}: {exc}"
    timings["score"] = round(time.time() - t, 1)

    t = time.time()
    sw_last = store.read("SELECT MAX(time) AS t FROM sw_hourly")["t"].iloc[0]
    kp_last = store.read("SELECT MAX(time) AS t FROM kp")["t"].iloc[0]
    exposure = None
    try:
        from .exposure import satellite_exposure
        exposure = satellite_exposure(store)
    except Exception as exc:  # noqa: BLE001  (optional: depends on Overhead + CelesTrak)
        errors["exposure"] = f"{type(exc).__name__}: {exc}"
    health = {"run_time": now, "issue_time": issue, "status": "ok" if not errors and storm_res.get("status") == "ok"
              else "degraded", "storm_status": storm_res.get("status"), "errors": errors, "timings_s": timings,
              "freshness": {"solar_wind_last_hour": sw_last, "kp_last_bin": kp_last,
                            "inputs_age_hours": storm_res.get("data_age_h")},
              "models": {"storm": storm_res.get("version"), "flare": flare_res.get("version")},
              "store": store.kind,
              "store_rows": {tb: store.count(tb) for tb in ("sw_hourly", "kp", "flares", "storm_forecasts",
                                                             "flare_forecasts")}}
    snap["exposure"] = exposure
    publish_all(site_dir, issue, storm_res, flare_res, snap, store, scorecard, health, read_registry(), _reports())
    timings["publish"] = round(time.time() - t, 1)
    total = round(time.time() - t_start, 1)
    store.upsert("runs", pd.DataFrame([{"run_time": now, "status": health["status"], "seconds": total,
                                        "detail": json.dumps(errors)[:2000]}]))
    p = storm_res.get("pred")
    msg = " ".join(f"P{h}h={p[f'p_storm_{h}h']:.2f}" for h in (3, 6, 12, 24)) if p is not None else "no model"
    print(f"[{issue}] {health['status']} in {total}s | storm {msg} | flare "
          f"{'' if 'pred' not in flare_res else 'PM={:.2f} PX={:.3f}'.format(flare_res['pred']['p_m_24h'], flare_res['pred']['p_x_24h'])}"
          f" | errors: {list(errors) or 'none'}")
    return health


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=settings.store_target,
                    help="PostgreSQL URL or SQLite path (default: DATABASE_URL, else the SQLite file)")
    ap.add_argument("--snapshot", default=None, help="SQLite snapshot to migrate into PostgreSQL on first run")
    ap.add_argument("--site", default=str(settings.publish_dir))
    ap.add_argument("--models", default=str(settings.models_dir))
    ap.add_argument("--seed", default=None, help="processed dataset dir used to backfill history on first run")
    a = ap.parse_args()
    run(a.store, Path(a.site), Path(a.models), Path(a.seed) if a.seed else None,
        snapshot=Path(a.snapshot) if a.snapshot else None)


if __name__ == "__main__":
    main()
