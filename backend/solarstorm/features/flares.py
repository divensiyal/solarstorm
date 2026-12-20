"""Feature engineering for 24-hour solar-flare forecasting (M-class and X-class).

Shared by training (NOAA archives since 1996) and live serving (SWPC real-time):
  flares : one row per GOES flare: peak_time, flux (true W/m^2)
  daily  : daily indices by UTC date: f107, ssn, ss_area, new_regions
  srs    : sunspot-region complexity summaries indexed by SRS issue time (00:30 UT daily)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SRS_COLS = ["n_regions", "total_area", "max_area", "n_gamma", "n_delta", "max_spots", "n_k_class",
            "n_compact", "max_extent"]


def _hourly_counts(flares: pd.DataFrame, lo: float, hi: float, idx: pd.DatetimeIndex) -> pd.Series:
    f = flares[(flares["flux"] >= lo) & (flares["flux"] < hi)]
    c = pd.Series(1.0, index=pd.DatetimeIndex(f["peak_time"]).floor("1h")).groupby(level=0).sum()
    return c.reindex(idx, fill_value=0.0)


def build_flare_features(flares: pd.DataFrame, daily: pd.DataFrame, srs: pd.DataFrame,
                         issue_times: pd.DatetimeIndex) -> pd.DataFrame:
    start = issue_times.min() - pd.Timedelta(days=120)
    lab = pd.date_range(start.floor("1h"), issue_times.max(), freq="1h", tz="UTC")
    fl = flares.dropna(subset=["peak_time", "flux"])
    c = _hourly_counts(fl, 1e-6, 1e-5, lab)
    m = _hourly_counts(fl, 1e-5, 1e-4, lab)
    x = _hourly_counts(fl, 1e-4, 1.0, lab)
    peak = (pd.Series(fl["flux"].to_numpy(), index=pd.DatetimeIndex(fl["peak_time"]).floor("1h"))
            .groupby(level=0).max().reindex(lab))

    hourly = pd.DataFrame(index=lab)
    for w in (24, 72):
        hourly[f"c_{w}h"] = c.rolling(w, min_periods=1).sum()
        hourly[f"m_{w}h"] = m.rolling(w, min_periods=1).sum()
        hourly[f"x_{w}h"] = x.rolling(w, min_periods=1).sum()
        hourly[f"logmax_{w}h"] = np.log10(peak.rolling(w, min_periods=1).max().fillna(1e-8).clip(lower=1e-8))
    hourly["m_7d"] = (m + x).rolling(24 * 7, min_periods=1).sum()
    for name, s in (("m", m + x), ("x", x)):
        last = pd.Series(lab.where(s.to_numpy() > 0), index=lab).ffill()
        hours = (lab - pd.DatetimeIndex(last)).total_seconds() / 3600
        hourly[f"hours_since_{name}"] = np.clip(np.nan_to_num(np.asarray(hours, float), nan=2000.0), 0, 2000)

    # issue time t uses hourly labels <= t-1h
    feats = hourly.reindex(issue_times - pd.Timedelta(hours=1))
    feats.index = issue_times

    prev_day = issue_times.normalize() - pd.Timedelta(days=1)
    for col in ("f107", "ssn", "ss_area", "new_regions"):
        s = daily[col].sort_index().ffill(limit=5) if col in daily else pd.Series(dtype=float)
        feats[f"{col}_prev"] = s.reindex(prev_day).to_numpy() if len(s) else np.nan
    if "f107" in daily:
        f = daily["f107"].sort_index()
        feats["f107_27d_ago"] = f.reindex(prev_day - pd.Timedelta(days=26)).to_numpy()  # rotation recurrence
        feats["f107_trend_3d"] = (f - f.shift(3)).reindex(prev_day).to_numpy()

    # latest SRS issued at or before t (issued 00:30 UT, describes the disk at 24:00 UT)
    if srs is not None and not srs.empty:
        s = srs[SRS_COLS].sort_index()
        pos = s.index.searchsorted(issue_times, side="right") - 1
        ok = pos >= 0
        vals = np.full((len(issue_times), len(SRS_COLS)), np.nan)
        vals[ok] = s.to_numpy()[pos[ok]]
        age = np.full(len(issue_times), np.nan)
        age[ok] = (issue_times[ok] - s.index[pos[ok]]).total_seconds() / 3600
        vals[age > 72] = np.nan  # stale report -> treat as missing
        for i, col in enumerate(SRS_COLS):
            feats[f"srs_{col}"] = vals[:, i]
    else:
        for col in SRS_COLS:
            feats[f"srs_{col}"] = np.nan
    # (no season/time-of-day features: flares don't care about Earth's calendar, and
    #  giving the model one would only let it memorise which years were active)
    feats.index.name = "issue_time"
    return feats
