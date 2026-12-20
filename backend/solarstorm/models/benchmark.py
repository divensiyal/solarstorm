"""Benchmarks: compare our forecasts with NOAA's official ones and naive baselines.

Fair-comparison rules
  * NOAA's forecast at issue time t = the latest NOAA product *issued at or before t*.
  * Storm probabilities: NOAA's "Geomagnetic Forecast" (issued 22:05 UT) gives P(storm)
    for the next UT day. We compare it with our 24-hour forecast issued at 00:00 UT for
    that same day (we have ~2h more data — stated in the report).
  * Short horizons: NOAA only issues a deterministic 3-hourly Kp forecast, so we compare
    yes/no skill (POD, FAR, TSS, HSS) and Kp error (MAE) at each horizon.
  * Flares: NOAA RSGA (issued 22:00 UT) day-1 M/X probabilities vs our 00:00 UT forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import STORM_KP
from .evaluate import binary_report, contingency


def _asof_issue(issue_times: pd.DatetimeIndex, noaa_issues: pd.DatetimeIndex) -> np.ndarray:
    noaa_issues = noaa_issues.sort_values()
    pos = noaa_issues.searchsorted(issue_times, side="right") - 1
    return pos


def noaa_kp_at_horizons(issue_times: pd.DatetimeIndex, kpf: pd.DataFrame, horizons) -> pd.DataFrame:
    """NOAA predicted max Kp over (t, t+h] and predicted Kp at t+h, from the latest issue <= t."""
    kpf = kpf.copy()
    kpf["issue_time"] = pd.to_datetime(kpf["issue_time"], utc=True)
    kpf["bin_time"] = pd.to_datetime(kpf["bin_time"], utc=True)
    issues = pd.DatetimeIndex(sorted(kpf["issue_time"].unique()))
    pos = _asof_issue(issue_times, issues)
    table = {it: g.set_index("bin_time")["kp_pred"] for it, g in kpf.groupby("issue_time")}
    out = {f"noaa_kpmax_{h}h": np.full(len(issue_times), np.nan) for h in horizons}
    out.update({f"noaa_kpend_{h}h": np.full(len(issue_times), np.nan) for h in horizons})
    for i, (t, p) in enumerate(zip(issue_times, pos, strict=False)):
        if p < 0 or (t - issues[p]) > pd.Timedelta(hours=30):
            continue
        s = table[issues[p]]
        for h in horizons:
            bins = pd.date_range(t.floor("3h"), (t + pd.Timedelta(hours=h - 1)).floor("3h"), freq="3h")
            vals = s.reindex(bins)
            if vals.notna().all():
                out[f"noaa_kpmax_{h}h"][i] = vals.max()
                out[f"noaa_kpend_{h}h"][i] = vals.iloc[-1]
    return pd.DataFrame(out, index=issue_times)


def storm_benchmark(pred: pd.DataFrame, Y: pd.DataFrame, X: pd.DataFrame, data: dict,
                    thresholds: dict, horizons) -> dict:
    """pred: our forecasts on the test period (p_storm_{h}h, kp_q50_{h}h)."""
    rep: dict = {"deterministic": {}, "daily_probability": None, "notes": []}
    kpf = data.get("noaa_kp_forecast")
    if kpf is not None and len(kpf):
        start = pd.to_datetime(kpf["issue_time"], utc=True).min()
        idx = pred.index[pred.index >= start]
        noaa = noaa_kp_at_horizons(idx, kpf, horizons)
        for h in horizons:
            y = Y.loc[idx, f"y_storm_{h}h"]
            ok = y.notna() & noaa[f"noaa_kpmax_{h}h"].notna()
            if ok.sum() < 100:
                continue
            yy = y[ok].astype(int)
            ours = pred.loc[idx[ok], f"p_storm_{h}h"] >= thresholds[h]
            theirs = noaa.loc[ok, f"noaa_kpmax_{h}h"] >= STORM_KP - 1e-6
            persist = X.loc[idx[ok], "kp_last"] >= STORM_KP - 1e-6
            row = {}
            for name, yhat in (("solarstorm", ours), ("noaa", theirs), ("persistence", persist)):
                c = contingency(yy, yhat)
                row[name] = {"pod": c.pod, "far": c.far, "tss": c.tss, "hss": c.hss, "hits": c.hits,
                             "misses": c.misses, "false_alarms": c.false_alarms}
            kp_true = Y.loc[idx[ok], f"kp_end_{h}h"]
            row["kp_mae"] = {
                "solarstorm": float((pred.loc[idx[ok], f"kp_q50_{h}h"] - kp_true).abs().mean())
                if f"kp_q50_{h}h" in pred else None,
                "noaa": float((noaa.loc[ok, f"noaa_kpend_{h}h"] - kp_true).abs().mean()),
                "persistence": float((X.loc[idx[ok], "kp_last"] - kp_true).abs().mean()),
            }
            row["n"], row["events"] = int(ok.sum()), int(yy.sum())
            row["period"] = [str(idx[ok].min()), str(idx[ok].max())]
            rep["deterministic"][str(h)] = row
    gm = data.get("noaa_geomag")
    if gm is not None and len(gm):
        g = gm[gm["lead_day"] == 1].copy()
        g["day"] = pd.to_datetime(g["day"], utc=True)
        g = g.drop_duplicates("day", keep="last").set_index("day")
        days = pred.index[(pred.index.hour == 0)].intersection(g.index)
        y = Y.loc[days, "y_storm_24h"]
        ok = y.notna() & g.loc[days, "p_storm"].notna()
        if ok.sum() > 50:
            d = days[ok]
            yy = y[ok].astype(int).to_numpy()
            rep["daily_probability"] = {
                "solarstorm": binary_report(yy, pred.loc[d, "p_storm_24h"].to_numpy()),
                "noaa": binary_report(yy, g.loc[d, "p_storm"].clip(0, 1).to_numpy()),
                "period": [str(d.min()), str(d.max())],
            }
            rep["notes"].append("Daily: NOAA 22:05 UT geomagnetic forecast (day 1) vs Solarstorm 00:00 UT "
                                "24-hour forecast for the same UT day.")
    return rep


def flare_benchmark(pred: pd.DataFrame, Y: pd.DataFrame, X: pd.DataFrame, data: dict) -> dict | None:
    rs = data.get("noaa_rsga")
    if rs is None or rs.empty:
        return None
    r = rs.copy()
    r.index = pd.to_datetime(r.index, utc=True)
    r = r[(r.index.hour >= 20) | (r.index.hour <= 1)]
    r["day"] = (r.index + pd.Timedelta(hours=6)).normalize()  # 22:00 issue -> next UT day
    r = r.drop_duplicates("day", keep="last").set_index("day")
    days = pred.index[pred.index.hour == 0].intersection(r.index)
    out = {"period": [str(days.min()), str(days.max())] if len(days) else None}
    for cls, col, pcol in (("m", "y_m_24h", "p_m_d1"), ("x", "y_x_24h", "p_x_d1")):
        y = Y.loc[days, col]
        ok = y.notna() & r.loc[days, pcol].notna()
        d = days[ok]
        if len(d) < 50:
            continue
        yy = y[ok].astype(int).to_numpy()
        persist = (X.loc[d, "m_24h"] + X.loc[d, "x_24h"] > 0) if cls == "m" else (X.loc[d, "x_24h"] > 0)
        out[cls] = {"solarstorm": binary_report(yy, pred.loc[d, f"p_{cls}_24h"].to_numpy()),
                    "noaa": binary_report(yy, r.loc[d, pcol].clip(0, 1).to_numpy()),
                    "persistence_binary": binary_report(yy, persist.astype(float).to_numpy(), threshold=0.5),
                    "n_days": int(len(d))}
    return out
