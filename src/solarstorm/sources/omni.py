"""NASA OMNIWeb hourly OMNI2 data (1963-present) — the training set.

OMNI merges solar-wind measurements from many spacecraft (IMP-8, Wind, ACE, DSCOVR...)
and time-shifts them to Earth's bow shock, with Kp, Dst, F10.7 and sunspot number
included on the same hourly grid. Format: omni2.text on the SPDF server.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

# 1-based word numbers from omni2.text -> our column names
_COLS = {1: "year", 2: "doy", 3: "hour", 9: "bt", 13: "bx", 16: "by", 17: "bz", 23: "temp", 24: "n",
         25: "v", 39: "kp10", 40: "ssn", 41: "dst", 42: "ae", 46: "p10", 50: "ap", 51: "f107"}
_FILL = {"bt": 999.9, "bx": 999.9, "by": 999.9, "bz": 999.9, "temp": 9999999.0, "n": 999.9, "v": 9999.0,
         "kp10": 99, "ssn": 999, "dst": 99999, "ae": 9999, "p10": 99999.99, "ap": 999, "f107": 999.9}


def parse_omni2(text: str) -> pd.DataFrame:
    """Parse an omni2_YYYY.dat file into an hourly frame indexed by hour start (UTC)."""
    raw = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None, engine="c")
    df = pd.DataFrame({name: raw[w - 1] for w, name in _COLS.items()})
    for col, fill in _FILL.items():
        df.loc[np.isclose(df[col].astype(float), fill), col] = np.nan
    t = (pd.to_datetime(df["year"].astype(int).astype(str), format="%Y", utc=True)
         + pd.to_timedelta(df["doy"] - 1, unit="D") + pd.to_timedelta(df["hour"], unit="h"))
    df.index = pd.DatetimeIndex(t, name="time")
    # Kp*10 uses 0,3,7,10,13,17,... -> snap to exact thirds (0.33, 0.67, 1.0, ...)
    df["kp"] = np.round(df["kp10"] / 10 * 3) / 3
    return df.drop(columns=["year", "doy", "hour", "kp10"])


def kp_3h_from_omni(omni: pd.DataFrame) -> pd.Series:
    """One Kp value per 3-hour bin (bins start at 00, 03, ..., 21 UT)."""
    kp = omni["kp"].dropna()
    return kp.groupby(kp.index.floor("3h")).first().rename("kp")


def daily_from_omni(omni: pd.DataFrame) -> pd.DataFrame:
    d = omni[["f107", "ssn"]].groupby(omni.index.normalize()).first()
    d.index.name = "date"
    return d
