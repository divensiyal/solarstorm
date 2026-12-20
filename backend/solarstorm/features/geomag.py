"""Feature engineering for geomagnetic-storm forecasting.

ONE function builds features for both training (NASA OMNI, 1995-today) and live
serving (NOAA real-time), which is the main defence against training/serving skew.

Inputs (all UTC):
  sw    : hourly solar wind, rows labelled by hour start, already at bow-shock time.
          columns bx, by, bz (GSM, nT), bt (|B|, nT), v (km/s), n (cm^-3), temp (K)
  kp3h  : Kp per 3-hour bin, indexed by bin start
  daily : daily indices indexed by UTC date (midnight): f107, ssn
Output: one row per *issue time* t (an hour boundary) using only data before t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import STORM_KP
from ..physics import dynamic_pressure_npa, electric_field_mv_m, newell_coupling

SW_COLS = ["bx", "by", "bz", "bt", "v", "n", "temp"]
MAX_GAP_H = 3  # interpolate solar-wind gaps up to 3 h (same rule live and in training)


def _hourly(sw: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    sw = sw[SW_COLS].sort_index()
    start = start or sw.index.min()
    end = end or sw.index.max()
    idx = pd.date_range(start.floor("1h"), end.floor("1h"), freq="1h", tz="UTC")
    raw = sw.reindex(idx)
    filled = raw.interpolate(limit=MAX_GAP_H, limit_area="inside")
    filled["missing"] = raw["bz"].isna().astype(float)
    return filled


def solar_wind_features(sw: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Per-hour derived quantities and trailing-window statistics, labelled by hour."""
    h = _hourly(sw, start, end)
    d = pd.DataFrame(index=h.index)
    d["bz"], d["by"], d["bt"], d["v"], d["n"] = h["bz"], h["by"], h["bt"], h["v"], h["n"]
    d["temp_log"] = np.log10(h["temp"].clip(lower=1e3))
    d["pdyn"] = dynamic_pressure_npa(h["n"], h["v"])
    d["ey"] = electric_field_mv_m(h["v"], h["bz"])
    d["newell"] = newell_coupling(h["v"], h["by"], h["bz"])
    d["bs"] = (-h["bz"]).clip(lower=0)  # southward component only
    theta = np.arctan2(h["by"], h["bz"])
    d["clock_sin"], d["clock_cos"] = np.sin(theta), np.cos(theta)

    for w in (3, 6, 12, 24):
        r = d.rolling(w, min_periods=max(1, w // 2))
        d[f"bz_mean_{w}h"] = r["bz"].mean()
        d[f"bz_min_{w}h"] = r["bz"].min()
        d[f"v_mean_{w}h"] = r["v"].mean()
        d[f"newell_mean_{w}h"] = r["newell"].mean()
        d[f"ey_mean_{w}h"] = r["ey"].mean()
        d[f"pdyn_max_{w}h"] = r["pdyn"].max()
        d[f"bt_max_{w}h"] = r["bt"].max()
    for w in (6, 12):
        d[f"south_hours_{w}h"] = (h["bz"] < -5).astype(float).rolling(w, min_periods=1).sum()
        d[f"missing_{w}h"] = h["missing"].rolling(w, min_periods=1).mean()
    d["bz_std_6h"] = d["bz"].rolling(6, min_periods=3).std()
    d["v_max_24h"] = d["v"].rolling(24, min_periods=6).max()
    d["n_max_6h"] = d["n"].rolling(6, min_periods=3).max()
    d["newell_sum_24h"] = d["newell"].rolling(24, min_periods=6).sum()
    # sudden jumps flag interplanetary shocks / CME arrivals
    d["dv_3h"] = d["v"] - d["v"].shift(3)
    d["dpdyn_3h"] = d["pdyn"] - d["pdyn"].shift(3)
    d["dbt_3h"] = d["bt"] - d["bt"].shift(3)
    return d


def kp_features(kp3h: pd.Series, issue_times: pd.DatetimeIndex) -> pd.DataFrame:
    """Kp history known at each issue time: only 3-hour bins that have *ended* by t."""
    kp3h = kp3h.dropna().sort_index()
    out = pd.DataFrame(index=issue_times)
    if kp3h.empty:
        for c in ("kp_last", "kp_prev", "kp_trend", "kp_max_24h", "kp_mean_24h", "hours_since_storm"):
            out[c] = np.nan
        return out
    # last completed bin start for issue time t is floor_3h(t) - 3h
    last_bin = issue_times.floor("3h") - pd.Timedelta(hours=3)
    full = kp3h.reindex(pd.date_range(kp3h.index.min(), max(kp3h.index.max(), last_bin.max()),
                                      freq="3h", tz="UTC"))
    out["kp_last"] = full.reindex(last_bin).to_numpy()
    out["kp_prev"] = full.shift(1).reindex(last_bin).to_numpy()
    out["kp_trend"] = out["kp_last"] - out["kp_prev"]
    out["kp_max_24h"] = full.rolling(8, min_periods=4).max().reindex(last_bin).to_numpy()
    out["kp_mean_24h"] = full.rolling(8, min_periods=4).mean().reindex(last_bin).to_numpy()
    storm_bins = full.index.to_series().where(full >= STORM_KP - 1e-6).ffill()
    since = (last_bin - pd.DatetimeIndex(storm_bins.reindex(last_bin))).total_seconds() / 3600 + 3
    out["hours_since_storm"] = np.clip(np.nan_to_num(np.asarray(since, dtype=float), nan=720.0), 0, 720)
    return out


ROTATION = pd.Timedelta(days=27)  # synodic solar rotation seen from Earth


def recurrence_features(swf: pd.DataFrame, kp3h: pd.Series, issue_times: pd.DatetimeIndex) -> pd.DataFrame:
    """What happened one solar rotation (27 days) ago in the window we are forecasting.

    Coronal holes live for months, so the fast wind they emit sweeps past Earth again every
    ~27 days. The max Kp and peak wind speed over (t-27d, t-27d+24h] is the classic
    "recurrence forecast" and the only way an L1-only model can see a high-speed stream
    coming a day ahead. All of it ended 26 days before t, so nothing leaks.
    """
    from ..targets import kp_to_hourly
    out = pd.DataFrame(index=issue_times)
    back = issue_times - ROTATION
    kp3h = kp3h.dropna()
    if len(kp3h):
        kp_h = kp_to_hourly(kp3h)
        fwd_max = kp_h[::-1].rolling(24, min_periods=12).max()[::-1]
        fwd_mean = kp_h[::-1].rolling(24, min_periods=12).mean()[::-1]
        out["kp_rec_max_24h"] = fwd_max.reindex(back).to_numpy()
        out["kp_rec_mean_24h"] = fwd_mean.reindex(back).to_numpy()
    else:
        out["kp_rec_max_24h"] = out["kp_rec_mean_24h"] = np.nan
    if "v" in swf and len(swf):
        vmax = swf["v"][::-1].rolling(24, min_periods=12).max()[::-1]
        out["v_rec_max_24h"] = vmax.reindex(back).to_numpy()
    else:
        out["v_rec_max_24h"] = np.nan
    return out


def daily_features(daily: pd.DataFrame, issue_times: pd.DatetimeIndex) -> pd.DataFrame:
    """Previous UT day's F10.7 and sunspot number (today's value isn't final yet)."""
    out = pd.DataFrame(index=issue_times)
    prev_day = issue_times.normalize() - pd.Timedelta(days=1)
    for col in ("f107", "ssn"):
        if col in daily:
            s = daily[col].sort_index().ffill(limit=5)
            out[f"{col}_prev"] = s.reindex(prev_day).to_numpy()
        else:
            out[f"{col}_prev"] = np.nan
    if "f107" in daily:
        f81 = daily["f107"].sort_index().rolling(81, min_periods=30, center=False).mean()
        out["f107_81d"] = f81.reindex(prev_day).to_numpy()
    return out


def time_features(issue_times: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame(index=issue_times)
    doy = issue_times.day_of_year.to_numpy()
    hr = issue_times.hour.to_numpy()
    # equinox seasons are stormier (Russell-McPherron effect) -> cyclic day-of-year
    out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    out["ut_sin"], out["ut_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    return out


def build_storm_features(sw: pd.DataFrame, kp3h: pd.Series, daily: pd.DataFrame,
                         issue_times: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Assemble the full feature matrix. Row t uses solar wind rows labelled <= t-1h."""
    swf = solar_wind_features(sw)
    if issue_times is None:
        issue_times = swf.index + pd.Timedelta(hours=1)
    swf_at_issue = swf.reindex(issue_times - pd.Timedelta(hours=1))
    swf_at_issue.index = issue_times
    feats = pd.concat([swf_at_issue, kp_features(kp3h, issue_times), recurrence_features(swf, kp3h, issue_times),
                       daily_features(daily, issue_times), time_features(issue_times)], axis=1)
    feats.index.name = "issue_time"
    return feats


FEATURE_COLUMNS: list[str] | None = None  # filled lazily by models from the training frame
