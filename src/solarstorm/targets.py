"""Forecast targets (labels). Built only from *future* data relative to the issue time.

Conventions (used everywhere in the project):
  * An hourly row labelled H covers the interval [H, H+1h).
  * A forecast is *issued* at an hour boundary t and may only use rows labelled <= t-1h.
  * "Storm within the next h hours" = the max Kp of every 3-hour Kp bin that overlaps
    (t, t+h] reaches 5- (4.67), NOAA's G1 threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FLARE_WINDOW_H, HORIZONS_H, STORM_KP


def kp_to_hourly(kp3h: pd.Series, index: pd.DatetimeIndex | None = None) -> pd.Series:
    """Spread each 3-hour Kp bin value onto the three hourly labels it covers."""
    kp3h = kp3h.sort_index()
    start = kp3h.index.min().floor("3h")
    end = kp3h.index.max() + pd.Timedelta(hours=2)
    hourly_idx = pd.date_range(start, end, freq="1h", tz=kp3h.index.tz)
    bins = hourly_idx.floor("3h")
    out = pd.Series(kp3h.reindex(bins).to_numpy(), index=hourly_idx, name="kp")
    return out if index is None else out.reindex(index)


def storm_targets(kp3h: pd.Series, issue_times: pd.DatetimeIndex,
                  horizons=HORIZONS_H, threshold: float = STORM_KP) -> pd.DataFrame:
    """For each issue time t and horizon h:
    y_storm_{h}h : 1 if max Kp over (t, t+h] >= threshold (NaN if Kp unknown)
    kp_max_{h}h  : that max Kp (regression target)
    kp_end_{h}h  : Kp of the bin containing t+h (point forecast target for drag models)
    """
    kp_h = kp_to_hourly(kp3h)
    out = pd.DataFrame(index=issue_times)
    for h in horizons:
        # hourly labels t .. t+h-1 cover (t, t+h]; forward-looking rolling max
        fwd_max = kp_h[::-1].rolling(h, min_periods=h).max()[::-1]
        end_val = kp_h.shift(-(h - 1))
        kmax = fwd_max.reindex(issue_times)
        out[f"kp_max_{h}h"] = kmax.to_numpy()
        out[f"kp_end_{h}h"] = end_val.reindex(issue_times).to_numpy()
        y = (kmax >= threshold - 1e-6).astype(float)
        y[kmax.isna()] = np.nan
        out[f"y_storm_{h}h"] = y.to_numpy()
    return out


def flare_targets(flares: pd.DataFrame, issue_times: pd.DatetimeIndex,
                  window_h: int = FLARE_WINDOW_H, coverage_end: pd.Timestamp | None = None) -> pd.DataFrame:
    """y_m_24h / y_x_24h: an M-or-greater / X-class flare peaks in (t, t+24h].

    `flares` needs columns peak_time (UTC) and flux (W/m^2, 0.1-0.8 nm, true/unscaled).
    Rows whose window runs past `coverage_end` (end of the event record) are NaN.
    """
    idx = issue_times
    lab = pd.date_range(idx.min(), idx.max() + pd.Timedelta(hours=window_h), freq="1h", tz=idx.tz)
    out = pd.DataFrame(index=idx)
    for name, thr in (("m", 1e-5), ("x", 1e-4)):
        f = flares.loc[flares["flux"] >= thr, "peak_time"]
        counts = pd.Series(1, index=f.dt.floor("1h")).groupby(level=0).sum()
        hourly = counts.reindex(lab, fill_value=0)
        fwd = hourly[::-1].rolling(window_h, min_periods=window_h).sum()[::-1]
        y = (fwd.reindex(idx) > 0).astype(float)
        if coverage_end is not None:
            y[idx + pd.Timedelta(hours=window_h) > coverage_end] = np.nan
        out[f"y_{name}_{window_h}h"] = y.to_numpy()
    return out
