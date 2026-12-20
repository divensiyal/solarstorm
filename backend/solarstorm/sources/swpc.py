"""NOAA SWPC real-time data: download + parse into tidy pandas frames.

Products used (all public JSON, CORS-enabled):
  /json/rtsw/rtsw_mag_1m.json      1-min IMF from the active L1 spacecraft (SOLAR-1 since 2026)
  /json/rtsw/rtsw_wind_1m.json     1-min solar wind plasma (speed, density, temperature)
  /json/rtsw/rtsw_ephemerides_1h.json  spacecraft positions (distance to Earth)
  /products/noaa-planetary-k-index.json          observed/estimated 3-hour Kp (7 days)
  /products/noaa-planetary-k-index-forecast.json NOAA's official 3-hour Kp forecast
  /json/goes/primary/xrays-1-day.json            GOES X-ray flux (flares)
  /json/goes/primary/xray-flares-7-day.json      detected flares
  /json/goes/primary/integral-protons-1-day.json energetic protons (radiation storms)
  /json/solar_probabilities.json                 NOAA's official flare probabilities
  /json/ovation_aurora_latest.json               OVATION aurora probability grid
Formats follow SWPC's 2026 restructuring (SCN 26-21): arrays of objects, numeric values.
"""

from __future__ import annotations

import time
from typing import Any

import httpx
import numpy as np
import pandas as pd

from ..config import settings
from ..physics import L1_DISTANCE_KM, propagate_to_bow_shock

UA = {"User-Agent": "solarstorm/1.0 (+https://github.com/divensiyal/solarstorm)"}


# ------------------------------------------------------------------ HTTP
def _get(url: str, retries: int = 3) -> httpx.Response:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = httpx.get(url, timeout=settings.http_timeout_s, headers=UA, follow_redirects=True)
            r.raise_for_status()
            return r
        except Exception as exc:  # network hiccups are common; back off and retry
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed after {retries} tries: {last}")


def fetch_json(path: str) -> Any:
    return _get(settings.swpc_base + path).json()


def fetch_text(path: str) -> str:
    return _get(settings.swpc_base + path).text


def _ts(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True, format="ISO8601")).rename(None)


# ------------------------------------------------------------------ solar wind
def parse_rtsw_mag(records: list[dict]) -> pd.DataFrame:
    """1-min GSM magnetic field from whichever L1 spacecraft SWPC marks active."""
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=["bx", "by", "bz", "bt", "source"])
    df = df[df["active"] == True]  # noqa: E712  (SOLAR-1 primary, ACE backup)
    out = pd.DataFrame({
        "bx": pd.to_numeric(df["bx_gsm"], errors="coerce").to_numpy(),
        "by": pd.to_numeric(df["by_gsm"], errors="coerce").to_numpy(),
        "bz": pd.to_numeric(df["bz_gsm"], errors="coerce").to_numpy(),
        "bt": pd.to_numeric(df["bt"], errors="coerce").to_numpy(),
        "source": df["source"].to_numpy(),
    }, index=_ts(df["time_tag"]))
    return out[~out.index.duplicated(keep="first")].sort_index()


def parse_rtsw_wind(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=["v", "n", "temp", "source"])
    df = df[df["active"] == True]  # noqa: E712
    out = pd.DataFrame({
        "v": pd.to_numeric(df["proton_speed"], errors="coerce").to_numpy(),
        "n": pd.to_numeric(df["proton_density"], errors="coerce").to_numpy(),
        "temp": pd.to_numeric(df["proton_temperature"], errors="coerce").to_numpy(),
        "source": df["source"].to_numpy(),
    }, index=_ts(df["time_tag"]).floor("1min"))
    return out[~out.index.duplicated(keep="first")].sort_index()


def parse_ephemeris_distance(records: list[dict]) -> float:
    """Distance (km) of the active L1 spacecraft from Earth, along the Sun-Earth line."""
    df = pd.DataFrame(records)
    if df.empty or "x_gse" not in df:
        return L1_DISTANCE_KM
    act = df[(df["active"] == True) & df["x_gse"].notna()]  # noqa: E712
    if act.empty:
        act = df[df["x_gse"].notna()]
    return float(act.sort_values("time_tag")["x_gse"].iloc[-1]) if not act.empty else L1_DISTANCE_KM


def solar_wind_minutes(mag: pd.DataFrame, wind: pd.DataFrame) -> pd.DataFrame:
    sw = mag[["bx", "by", "bz", "bt"]].join(wind[["v", "n", "temp"]], how="outer")
    sw["source"] = mag["source"].reindex(sw.index).fillna(wind["source"].reindex(sw.index))
    return sw.sort_index()


def hourly_at_bow_shock(minutes: pd.DataFrame, now: pd.Timestamp,
                        distance_km: float = L1_DISTANCE_KM, min_minutes: int = 20) -> pd.DataFrame:
    """Propagate 1-min L1 data to the bow shock, then average into hours (OMNI-style).

    Only *completed* hours are returned (label <= now - 1h), so the live feature
    builder can't accidentally use a half-filled hour the model never saw in training.
    """
    num = minutes[["bx", "by", "bz", "bt", "v", "n", "temp"]].astype(float)
    shifted = propagate_to_bow_shock(num, "v", distance_km)
    grp = shifted.resample("1h")
    hourly = grp.mean()
    hourly["n_minutes"] = grp["bz"].count()
    hourly.loc[hourly["n_minutes"] < min_minutes, ["bx", "by", "bz", "bt"]] = np.nan
    plasma_n = grp["v"].count()
    hourly.loc[plasma_n < min_minutes, ["v", "n", "temp"]] = np.nan
    hourly = hourly[hourly.index <= now.floor("1h") - pd.Timedelta(hours=1)]
    src = minutes["source"].dropna()
    hourly["source"] = src.iloc[-1] if len(src) else None
    return hourly


# ------------------------------------------------------------------ Kp
def parse_kp(records: list[dict]) -> pd.DataFrame:
    """Observed/estimated 3-hour Kp. Columns: kp, status."""
    df = pd.DataFrame(records)
    kcol = "Kp" if "Kp" in df else "kp"
    out = pd.DataFrame({"kp": pd.to_numeric(df[kcol], errors="coerce").to_numpy()}, index=_ts(df["time_tag"]))
    out["status"] = "observed"
    return out.sort_index()


def parse_kp_forecast(records: list[dict]) -> pd.DataFrame:
    """NOAA official Kp product: columns kp, status (observed|estimated|predicted), noaa_scale."""
    df = pd.DataFrame(records)
    out = pd.DataFrame({"kp": pd.to_numeric(df["kp"], errors="coerce").to_numpy(),
                        "status": df["observed"].to_numpy(),
                        "noaa_scale": df.get("noaa_scale", pd.Series([None] * len(df))).to_numpy()},
                       index=_ts(df["time_tag"]))
    return out.sort_index()


def parse_kp_1m(records: list[dict]) -> pd.Series:
    df = pd.DataFrame(records)
    return pd.Series(pd.to_numeric(df["estimated_kp"], errors="coerce").to_numpy(),
                     index=_ts(df["time_tag"]), name="kp_est").sort_index()


# ------------------------------------------------------------------ X-rays, flares, protons
def parse_xrays(records: list[dict]) -> pd.DataFrame:
    """GOES flux: columns long (0.1-0.8 nm, flare class channel) and short (0.05-0.4 nm)."""
    df = pd.DataFrame(records)
    df["t"] = _ts(df["time_tag"])
    piv = df.pivot_table(index="t", columns="energy", values="flux", aggfunc="first")
    out = pd.DataFrame(index=piv.index)
    out["long"] = piv.get("0.1-0.8nm")
    out["short"] = piv.get("0.05-0.4nm")
    return out.sort_index()


def parse_flares(records: list[dict]) -> pd.DataFrame:
    """GOES flare list -> begin_time, peak_time, end_time, cls, flux (W/m^2, unscaled)."""
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=["begin_time", "peak_time", "end_time", "cls", "flux", "region"])
    out = pd.DataFrame({
        "begin_time": pd.to_datetime(df["begin_time"], utc=True, errors="coerce"),
        "peak_time": pd.to_datetime(df["max_time"], utc=True, errors="coerce"),
        "end_time": pd.to_datetime(df["end_time"], utc=True, errors="coerce"),
        "cls": df["max_class"],
        "flux": pd.to_numeric(df["max_xrlong"], errors="coerce"),
    })
    out["region"] = None
    return out.dropna(subset=["peak_time"]).drop_duplicates("peak_time").sort_values("peak_time")


def parse_protons(records: list[dict], energy: str = ">=10 MeV") -> pd.Series:
    df = pd.DataFrame(records)
    df = df[df["energy"] == energy]
    return pd.Series(pd.to_numeric(df["flux"], errors="coerce").to_numpy(), index=_ts(df["time_tag"]),
                     name="protons_10mev").sort_index()


def parse_f107(records: list[dict]) -> pd.Series:
    """Daily observed F10.7 (the 20 UT 'Noon' Penticton measurement), indexed by UTC date."""
    df = pd.DataFrame(records)
    df = df[df.get("reporting_schedule", "Noon") == "Noon"]
    t = _ts(df["time_tag"])
    s = pd.Series(pd.to_numeric(df["flux"], errors="coerce").to_numpy(), index=t.normalize(), name="f107")
    return s[~s.index.duplicated(keep="first")].sort_index()


def parse_solar_probabilities(records: list[dict]) -> pd.DataFrame:
    """NOAA official flare probabilities (%), by issue date."""
    df = pd.DataFrame(records)
    out = pd.DataFrame({"p_m": pd.to_numeric(df["m_class_1_day"], errors="coerce").to_numpy() / 100,
                        "p_x": pd.to_numeric(df["x_class_1_day"], errors="coerce").to_numpy() / 100,
                        "p_c": pd.to_numeric(df["c_class_1_day"], errors="coerce").to_numpy() / 100},
                       index=_ts(df["date"]))
    return out.sort_index()


def parse_noaa_scales(d: dict) -> dict:
    """Current (key '0') and 24h-max (key '-1') NOAA R/S/G scale levels, plus 3-day outlook."""
    def lvl(block: dict, k: str):
        try:
            return int(block[k]["Scale"]) if block[k]["Scale"] not in (None, "") else None
        except (KeyError, TypeError, ValueError):
            return None
    cur = d.get("0", {})
    out = {"current": {k: lvl(cur, k) for k in ("R", "S", "G")},
           "max_24h": {k: lvl(d.get("-1", {}), k) for k in ("R", "S", "G")}, "outlook": []}
    for key in ("1", "2", "3"):
        b = d.get(key)
        if b:
            out["outlook"].append({"date": b.get("DateStamp"), "G": lvl(b, "G"),
                                   "R_minor_prob": b.get("R", {}).get("MinorProb"),
                                   "R_major_prob": b.get("R", {}).get("MajorProb"),
                                   "S_prob": b.get("S", {}).get("Prob")})
    return out


def parse_ovation(d: dict) -> pd.DataFrame:
    """OVATION aurora grid: lon (0-359), lat (-90..90), prob (% chance of visible aurora)."""
    arr = np.asarray(d["coordinates"], dtype=float)
    df = pd.DataFrame(arr, columns=["lon", "lat", "prob"])
    df.attrs["observation_time"] = d.get("Observation Time")
    df.attrs["forecast_time"] = d.get("Forecast Time")
    return df


def aurora_at(ovation: pd.DataFrame, lat: float, lon: float) -> float:
    """Aurora probability at the nearest OVATION grid cell, using the max over +-1 degree."""
    lon360 = lon % 360
    near = ovation[(ovation["lat"].sub(lat).abs() <= 1) &
                   (((ovation["lon"] - lon360 + 180) % 360 - 180).abs() <= 1)]
    return float(near["prob"].max()) if not near.empty else 0.0
