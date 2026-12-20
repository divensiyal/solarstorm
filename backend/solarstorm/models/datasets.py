"""Turn the processed historical Parquet files into (features, targets) matrices."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..features.flares import build_flare_features
from ..features.geomag import SW_COLS, build_storm_features
from ..targets import flare_targets, storm_targets


def load_processed(d: str | Path) -> dict[str, pd.DataFrame]:
    d = Path(d)
    out = {}
    for name in ("omni", "kp3h", "daily", "flares", "srs", "noaa_rsga", "noaa_kp_forecast", "noaa_geomag"):
        p = d / f"{name}.parquet"
        if p.exists():
            out[name] = pd.read_parquet(p)
    return out


def storm_matrix(data: dict, start: str = "1995-01-03") -> tuple[pd.DataFrame, pd.DataFrame]:
    om = data["omni"]
    kp3h = data["kp3h"]["kp"]
    daily = data["daily"]
    sw = om[SW_COLS]
    # issue times: every hour while OMNI has data (Kp is needed for targets)
    end = kp3h.dropna().index.max() + pd.Timedelta(hours=3)
    issue = pd.date_range(pd.Timestamp(start, tz="UTC"), end, freq="1h")
    X = build_storm_features(sw, kp3h, daily, issue)
    Y = storm_targets(kp3h, issue)
    # a target is only valid if the Kp record covers the whole window
    last_bin_end = kp3h.dropna().index.max() + pd.Timedelta(hours=3)
    for h in (3, 6, 12, 24):
        bad = issue + pd.Timedelta(hours=h) > last_bin_end
        Y.loc[bad, [f"y_storm_{h}h", f"kp_max_{h}h", f"kp_end_{h}h"]] = float("nan")
    return X, Y


def flare_matrix(data: dict, start: str = "1996-03-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    fl = data["flares"]
    end = fl["peak_time"].max().floor("1h")
    issue = pd.date_range(pd.Timestamp(start, tz="UTC"), end, freq="1h")
    X = build_flare_features(fl, data["daily"], data.get("srs"), issue)
    Y = flare_targets(fl, issue, coverage_end=end)
    return X, Y
