"""Step 5: write the static JSON API (served by GitHub Pages at <site>/api/v1/...).

Static JSON on a CDN is the most reliable free "API": no server to sleep or crash,
CORS-enabled, cached worldwide. The FastAPI service (api/app.py) exposes the same
schemas plus history queries for clients that need them.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.schemas import DragInputs, DragPoint, FlareForecast, ModelInfo, StormForecast, StormHorizon
from ..config import HORIZONS_H, ROOT, STORM_KP, settings
from ..physics import kp_to_ap, kp_to_g_scale
from .risk import aurora_outlook, impact_levels


def _f(x):
    """JSON-safe float with 6 significant digits (X-ray fluxes are ~1e-7, so no fixed decimals)."""
    try:
        x = float(x)
        return None if math.isnan(x) or math.isinf(x) else float(f"{x:.6g}")
    except (TypeError, ValueError):
        return None


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    path.write_text(json.dumps(obj, separators=(",", ":"), default=str, allow_nan=False))


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _f(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def storm_forecast(issue, storm_res, snap) -> StormForecast:
    feats = storm_res["features"].iloc[0]
    pred = storm_res.get("pred")
    fc = snap.get("noaa_kp_fc")
    hz = []
    for h in HORIZONS_H:
        noaa_max = None
        if fc is not None:
            bins = pd.date_range(issue.floor("3h"), (issue + pd.Timedelta(hours=h - 1)).floor("3h"), freq="3h")
            vals = fc["kp"].reindex(bins)
            noaa_max = _f(vals.max()) if vals.notna().all() else None
        kp_med = _f(pred.get(f"kp_q50_{h}h")) if pred is not None else None
        p = _f(pred.get(f"p_storm_{h}h")) if pred is not None else None
        thr = storm_res.get("thresholds", {}).get(h)
        hz.append(StormHorizon(hours=h, valid_until=issue + pd.Timedelta(hours=h), p_storm=p,
                               alert=(p >= thr) if (p is not None and thr is not None) else None,
                               kp_median=kp_med, kp_p10=_f(pred.get(f"kp_q10_{h}h")) if pred is not None else None,
                               kp_p90=_f(pred.get(f"kp_q90_{h}h")) if pred is not None else None,
                               g_scale_median=kp_to_g_scale(kp_med) if kp_med is not None else None,
                               noaa_kp_max=noaa_max,
                               noaa_storm=(noaa_max >= STORM_KP - 1e-6) if noaa_max is not None else None))
    kp1m = snap.get("kp_1m")
    return StormForecast(
        issued=issue, status=storm_res.get("status", "ok"),
        model=ModelInfo(family="storm", version=storm_res.get("version"), kind=storm_res.get("kind")),
        horizons=hz, kp_last=_f(feats.get("kp_last")),
        kp_estimated_now=_f(kp1m.dropna().iloc[-1]) if kp1m is not None and len(kp1m.dropna()) else None,
        g_scale_now=kp_to_g_scale(_f(feats.get("kp_last"))),
        inputs_age_hours=_f(storm_res.get("data_age_h")),
        solar_wind_source=(snap.get("sw_now") or {}).get("source"))


def flare_forecast(issue, flare_res, snap) -> FlareForecast:
    pred = flare_res.get("pred")
    nf = snap.get("noaa_flare")
    noaa_m = noaa_x = None
    if nf is not None and len(nf):
        today = nf[nf.index.normalize() == issue.normalize()]
        row = today.iloc[-1] if len(today) else nf.sort_index().iloc[-1]
        noaa_m, noaa_x = _f(row["p_m"]), _f(row["p_x"])
    f7 = snap.get("flares_7d")
    counts = None
    if f7 is not None and len(f7):
        last = f7[f7["peak_time"] > issue - pd.Timedelta(hours=24)]
        counts = {"C": int(((last.flux >= 1e-6) & (last.flux < 1e-5)).sum()),
                  "M": int(((last.flux >= 1e-5) & (last.flux < 1e-4)).sum()), "X": int((last.flux >= 1e-4).sum())}
    return FlareForecast(issued=issue, model=ModelInfo(family="flare", version=flare_res.get("version")),
                         p_m=_f(pred["p_m_24h"]) if pred is not None else None,
                         p_x=_f(pred["p_x_24h"]) if pred is not None else None,
                         noaa_p_m=noaa_m, noaa_p_x=noaa_x,
                         xray_now_class=(snap.get("xray_now") or {}).get("class"), flares_24h=counts,
                         status=flare_res.get("status", "ok"))


def drag_inputs(issue, storm_res, snap, store) -> DragInputs:
    """3-hourly Kp/ap timeline: observed (past 3 days) -> Solarstorm (next 24 h) -> NOAA (to day 3)."""
    pts: list[DragPoint] = []
    kp_obs = store.series_frame("kp", since=issue - pd.Timedelta(days=3))
    for t, r in (kp_obs.iterrows() if not kp_obs.empty else []):
        if t + pd.Timedelta(hours=3) <= issue:
            pts.append(DragPoint(time=t, kp=_f(r["kp"]), ap=_f(kp_to_ap(r["kp"])), source="observed"))
    pred = storm_res.get("pred")
    covered = set()
    if pred is not None:
        # model gives Kp at the end of each horizon; map each future bin to the first horizon that covers it
        for b in pd.date_range(issue.floor("3h"), issue + pd.Timedelta(hours=23), freq="3h"):
            lead = (b + pd.Timedelta(hours=3) - issue) / pd.Timedelta(hours=1)
            h = next(h for h in HORIZONS_H if h >= min(lead, 24))
            k = _f(pred.get(f"kp_q50_{h}h"))
            pts.append(DragPoint(time=b, kp=k, kp_p10=_f(pred.get(f"kp_q10_{h}h")), kp_p90=_f(pred.get(f"kp_q90_{h}h")),
                                 ap=_f(kp_to_ap(k)) if k is not None else None, source="solarstorm"))
            covered.add(b)
    fc = snap.get("noaa_kp_fc")
    if fc is not None:
        for t, r in fc[(fc.index >= issue.floor("3h")) & (fc["status"] == "predicted")].iterrows():
            if t not in covered:
                pts.append(DragPoint(time=t, kp=_f(r["kp"]), ap=_f(kp_to_ap(r["kp"])), source="noaa"))
    f45 = snap.get("forecast45") or {}
    data = pd.DataFrame(f45.get("data", []))
    f107_fc, ap_fc = [], []
    if not data.empty:
        for metric, target in (("f107", f107_fc), ("ap", ap_fc)):
            for _, r in data[data["metric"] == metric].iterrows():
                target.append({"date": str(r["time"])[:10], "value": _f(r["value"])})
    daily = store.read("SELECT date, f107 FROM daily ORDER BY date", parse_dates=["date"])
    f_obs = _f(daily["f107"].dropna().iloc[-1]) if not daily.empty and daily["f107"].notna().any() else None
    f81 = _f(daily["f107"].dropna().tail(81).mean()) if not daily.empty and daily["f107"].notna().sum() > 30 else None
    p24 = _f(pred.get("p_storm_24h")) if pred is not None else None
    return DragInputs(issued=issue, kp_3h=sorted(pts, key=lambda p: p.time), ap_daily_forecast=ap_fc[:7],
                      f107_observed=f_obs, f107_81day_mean=f81, f107_forecast=f107_fc[:45], p_storm_24h=p24,
                      notes="ap from the standard Kp->ap table. For NRLMSISE-00 use f107 (previous day), "
                            "f107_81day_mean and the 3-hourly ap; for 24h+ leads NOAA's forecast is used.")


def conditions(issue, snap, storm_fc: StormForecast, store) -> dict:
    sw = snap.get("sw_now") or {}
    minutes = snap.get("sw_minutes")
    series = []
    if minutes is not None and len(minutes):
        m5 = minutes[["bz", "bt", "v", "n"]].astype(float).resample("10min").mean().tail(6 * 24)
        series = [{"t": t.isoformat(), **{k: _f(v) for k, v in r.items()}} for t, r in m5.iterrows()]
    xr = snap.get("xrays")
    xseries = []
    if xr is not None and len(xr):
        x5 = xr[["long", "short"]].resample("10min").max().tail(6 * 24)
        xseries = [{"t": t.isoformat(), "long": _f(r["long"]), "short": _f(r["short"])} for t, r in x5.iterrows()]
    kp_obs = store.series_frame("kp", since=issue - pd.Timedelta(days=7))
    kp_hist = [{"t": t.isoformat(), "kp": _f(r["kp"])} for t, r in kp_obs.iterrows()] if not kp_obs.empty else []
    fc = snap.get("noaa_kp_fc")
    kp_fc = [{"t": t.isoformat(), "kp": _f(r["kp"]), "status": r["status"]}
             for t, r in fc[fc.index >= issue.floor("3h")].iterrows()] if fc is not None else []
    flares = []
    f7 = snap.get("flares_7d")
    if f7 is not None:
        flares = [{"peak": r.peak_time.isoformat(), "class": r.cls, "flux": _f(r.flux)}
                  for r in f7.sort_values("peak_time", ascending=False).head(40).itertuples()]
    kp24_med = max([h.kp_median or 0 for h in storm_fc.horizons] + [0])
    protons = snap.get("protons") or {}
    xray_now = snap.get("xray_now") or {}
    scales = snap.get("scales") or {}
    s_now = protons.get("s_scale_now") or 0
    r_now = xray_now.get("r_scale_now") or 0
    kp_now = storm_fc.kp_estimated_now if storm_fc.kp_estimated_now is not None else storm_fc.kp_last
    p24 = next((h.p_storm for h in storm_fc.horizons if h.hours == 24), None)
    aur = {}
    ov = snap.get("ovation")
    if ov is not None:
        north = ov[(ov["lat"] >= 35) & (ov["prob"] >= 5)]
        aur = {"observation_time": ov.attrs.get("observation_time"), "forecast_time": ov.attrs.get("forecast_time"),
               "north_points": north[["lon", "lat", "prob"]].astype(int).values.tolist()}
    dst = snap.get("dst")
    dst_now = _f(dst.dropna().iloc[-1]) if dst is not None and len(dst.dropna()) else None
    travel_min = None
    if sw.get("speed"):
        travel_min = round((snap.get("l1_distance_km", 1.5e6) - 13 * 6371) / sw["speed"] / 60)
    regions = snap.get("regions")
    reg_list = regions.to_dict("records") if regions is not None and len(regions) else []
    return _clean({
        "updated": issue, "solar_wind": {**sw, "l1_to_earth_minutes": travel_min, "series": series},
        "xray": {**xray_now, "series": xseries}, "flares_7d": flares, "protons": {k: v for k, v in protons.items()},
        "kp": {"last": storm_fc.kp_last, "estimated_now": storm_fc.kp_estimated_now, "history": kp_hist,
               "noaa_forecast": kp_fc}, "dst_now": dst_now, "scales": scales,
        "impacts": impact_levels(kp_now, kp24_med, s_now, r_now, p24),
        "aurora": {**aurora_outlook(kp_now, kp24_med), **aur}, "regions": reg_list,
        "satellite_exposure": snap.get("exposure"),
        "images": {  # all served by NOAA SWPC (CORS-friendly, reliable); SDO's own server often times out
            "suvi_195": f"{settings.swpc_base}/images/animations/suvi/primary/195/latest.png",
            "suvi_171": f"{settings.swpc_base}/images/animations/suvi/primary/171/latest.png",
            "suvi_304": f"{settings.swpc_base}/images/animations/suvi/primary/304/latest.png",
            "suvi_094": f"{settings.swpc_base}/images/animations/suvi/primary/094/latest.png",
            "hmi_sunspots": f"{settings.swpc_base}/images/animations/sdo-hmii/latest.jpg",
            "ccor2": f"{settings.swpc_base}/images/animations/ccor2/latest.jpg",
            "lasco_c3": f"{settings.swpc_base}/images/animations/lasco-c3/latest.jpg",
            "aurora_north": f"{settings.swpc_base}/images/aurora-forecast-northern-hemisphere.jpg",
            "aurora_south": f"{settings.swpc_base}/images/aurora-forecast-southern-hemisphere.jpg",
        },
    })


def history(store, days: int = 14) -> dict:
    since = (pd.Timestamp.now('UTC') - pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    s = store.read("SELECT * FROM storm_forecasts WHERE issue_time >= ? ORDER BY issue_time", (since,))
    f = store.read("SELECT * FROM flare_forecasts WHERE issue_time >= ? ORDER BY issue_time", (since,))
    return _clean({"storm": s.replace({np.nan: None}).to_dict("records"),
                   "flare": f.replace({np.nan: None}).to_dict("records")})


def publish_all(out_dir: Path, issue, storm_res, flare_res, snap, store, scorecard: dict, health: dict,
                registry: dict, reports: dict) -> None:
    api = out_dir / "api" / "v1"
    sf = storm_forecast(issue, storm_res, snap)
    _write(api / "storm" / "latest.json", sf)
    _write(api / "flare" / "latest.json", flare_forecast(issue, flare_res, snap))
    _write(api / "drag" / "latest.json", drag_inputs(issue, storm_res, snap, store))
    _write(api / "conditions" / "latest.json", conditions(issue, snap, sf, store))
    _write(api / "history.json", history(store))
    _write(api / "scorecard.json", _clean({"live": scorecard, "backtest": reports}))
    exp_path = ROOT / "reports" / "experiments.json"
    experiments = json.loads(exp_path.read_text()).get("runs", []) if exp_path.exists() else []
    _write(api / "models.json", _clean({"registry": registry, "experiments": experiments}))
    aditya = ROOT / "reports" / "aditya_summary.json"
    if aditya.exists():
        (api / "aditya").mkdir(parents=True, exist_ok=True)
        (api / "aditya" / "summary.json").write_text(aditya.read_text())
    _write(api / "health.json", _clean(health))
    _write(api / "index.json", {
        "name": "Solarstorm space-weather API", "version": "v1", "updated": issue.isoformat(),
        "endpoints": {
            "storm/latest.json": "Geomagnetic storm probabilities (Kp>=5-) for the next 3, 6, 12, 24 h + Kp quantiles",
            "flare/latest.json": "P(M-class) and P(X-class) flare in the next 24 h",
            "drag/latest.json": "3-hourly Kp/ap timeline + F10.7 for atmospheric-drag models (Kessler)",
            "conditions/latest.json": "Live solar wind, X-rays, Kp, protons, NOAA scales, impacts, aurora",
            "history.json": "Last 14 days of Solarstorm and NOAA forecasts",
            "scorecard.json": "Live verification vs observations and NOAA + historical backtest",
            "models.json": "Model registry: versions, metrics, which one is in production",
            "health.json": "Pipeline run status and data freshness",
        },
        "update_cadence": "hourly", "base_url": f"{settings.site_url}/api/v1/",
    })
