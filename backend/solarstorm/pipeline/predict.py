"""Step 2: build features from the store (same code as training) and run the models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import HORIZONS_H, STORM_KP
from ..features.flares import build_flare_features
from ..features.geomag import SW_COLS, build_storm_features, kp_features, solar_wind_features
from ..models.bundle import load_bundle, resolve_model_path
from ..models.deep import sequence_frame
from .store import Store


def load_models(models_dir: Path):
    sp, fp = resolve_model_path("storm", models_dir), resolve_model_path("flare", models_dir)
    return (load_bundle(sp) if sp else None), (load_bundle(fp) if fp else None)


def _daily(store: Store, since: pd.Timestamp) -> pd.DataFrame:
    d = store.read("SELECT * FROM daily WHERE date >= ?", (since.strftime("%Y-%m-%dT%H:%M:%SZ"),), parse_dates=["date"])
    return d.set_index("date").sort_index() if not d.empty else pd.DataFrame(columns=["f107", "ssn"])


def predict_storm(store: Store, issue: pd.Timestamp, bundle) -> dict:
    sw = store.series_frame("sw_hourly", since=issue - pd.Timedelta(days=30))
    kp = store.series_frame("kp", since=issue - pd.Timedelta(days=30))
    kp3h = kp["kp"] if not kp.empty else pd.Series(dtype=float)
    daily = _daily(store, issue - pd.Timedelta(days=120))
    if sw.empty:
        sw = pd.DataFrame(columns=SW_COLS, index=pd.DatetimeIndex([issue - pd.Timedelta(hours=2)], tz="UTC"))
    sw = sw[SW_COLS].astype(float)
    idx = pd.DatetimeIndex([issue])
    feats = build_storm_features(sw, kp3h, daily, idx)
    last_label = sw.dropna(subset=["bz"]).index.max() if sw["bz"].notna().any() else None
    age_h = None if last_label is None else (issue - pd.Timedelta(hours=1) - last_label) / pd.Timedelta(hours=1)
    out = {"features": feats, "data_age_h": age_h, "status": "ok" if age_h is not None and age_h <= 3 else "degraded"}
    if bundle is None:
        out["status"] = "no-model"
        return out
    swf = solar_wind_features(sw)
    ctx = None
    if len(swf) and not kp3h.empty:
        kpk = kp_features(kp3h, swf.index + pd.Timedelta(hours=1))["kp_last"]
        kpk.index = swf.index
        ctx = {"seq_frame": sequence_frame(swf, kpk)}
    pred = bundle.predict(feats, context=ctx)
    out["pred"] = pred.iloc[0]
    out["thresholds"] = {h: float(bundle.classifiers[h].threshold) for h in bundle.classifiers}
    out["version"] = bundle.version
    return out


def predict_flare(store: Store, issue: pd.Timestamp, bundle) -> dict:
    since = issue - pd.Timedelta(days=150)
    fl = store.read("SELECT peak_time, flux FROM flares WHERE peak_time >= ?", (since.strftime("%Y-%m-%dT%H:%M:%SZ"),),
                    parse_dates=["peak_time"])
    daily = _daily(store, since)
    srs = store.read("SELECT * FROM srs", parse_dates=["issue_time"])
    srs = srs.set_index("issue_time").sort_index() if not srs.empty else None
    feats = build_flare_features(fl, daily, srs, pd.DatetimeIndex([issue]))
    out = {"features": feats}
    if bundle is None:
        out["status"] = "no-model"
        return out
    out["pred"] = bundle.predict(feats).iloc[0]
    out["version"] = bundle.version
    out["status"] = "ok"
    return out


def noaa_storm_rows(fc: pd.DataFrame, issue: pd.Timestamp) -> pd.DataFrame:
    """NOAA's official Kp forecast expressed in our horizon format (deterministic yes/no)."""
    rows = []
    for h in HORIZONS_H:
        bins = pd.date_range(issue.floor("3h"), (issue + pd.Timedelta(hours=h - 1)).floor("3h"), freq="3h")
        vals = fc["kp"].reindex(bins)
        if vals.notna().all():
            kmax = float(vals.max())
            rows.append({"issue_time": issue, "source": "noaa", "model_version": "SWPC", "horizon_h": h,
                         "p_storm": float(kmax >= STORM_KP - 1e-6), "yes": int(kmax >= STORM_KP - 1e-6),
                         "kp_pred": float(vals.iloc[-1]), "kp_lo": np.nan, "kp_hi": np.nan, "kp_max_pred": kmax})
    return pd.DataFrame(rows)


def our_storm_rows(res: dict, issue: pd.Timestamp) -> pd.DataFrame:
    if "pred" not in res:
        return pd.DataFrame()
    p = res["pred"]
    rows = []
    for h in HORIZONS_H:
        rows.append({"issue_time": issue, "source": "solarstorm", "model_version": res["version"], "horizon_h": h,
                     "p_storm": float(p[f"p_storm_{h}h"]), "yes": int(p[f"p_storm_{h}h"] >= res["thresholds"][h]),
                     "kp_pred": float(p.get(f"kp_q50_{h}h", np.nan)), "kp_lo": float(p.get(f"kp_q10_{h}h", np.nan)),
                     "kp_hi": float(p.get(f"kp_q90_{h}h", np.nan)), "kp_max_pred": np.nan})
    return pd.DataFrame(rows)
