"""Step 1 of the hourly pipeline: fetch every live NOAA product and store it.

Each product is fetched independently; one failing endpoint degrades the run instead
of killing it (the failure is recorded in health.json and shown on the dashboard).
"""

from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from ..physics import flux_to_class, r_scale, s_scale
from ..sources import noaa_text, swpc
from .store import Store

JSON_PRODUCTS = {
    "mag": "/json/rtsw/rtsw_mag_1m.json",
    "wind": "/json/rtsw/rtsw_wind_1m.json",
    "ephem": "/json/rtsw/rtsw_ephemerides_1h.json",
    "kp": "/products/noaa-planetary-k-index.json",
    "kp_fc": "/products/noaa-planetary-k-index-forecast.json",
    "kp_1m": "/json/planetary_k_index_1m.json",
    "xrays": "/json/goes/primary/xrays-1-day.json",
    "flares": "/json/goes/primary/xray-flares-7-day.json",
    "protons": "/json/goes/primary/integral-protons-1-day.json",
    "f107": "/json/f107_cm_flux.json",
    "solar_prob": "/json/solar_probabilities.json",
    "scales": "/products/noaa-scales.json",
    "ovation": "/json/ovation_aurora_latest.json",
    "forecast45": "/json/45-day-forecast.json",
    "dst": "/products/kyoto-dst.json",
}
TEXT_PRODUCTS = {
    "dsd": "/text/daily-solar-indices.txt",
    "srs": "/text/srs.txt",
    "geomag_fc": "/text/3-day-geomag-forecast.txt",
    "three_day": "/text/3-day-forecast.txt",
}


def fetch_all() -> tuple[dict, dict]:
    raw, errors = {}, {}

    def get(item):
        key, path, kind = item
        try:
            return key, (swpc.fetch_json(path) if kind == "json" else swpc.fetch_text(path)), None
        except Exception as exc:  # noqa: BLE001
            return key, None, f"{type(exc).__name__}: {exc}"
    items = [(k, p, "json") for k, p in JSON_PRODUCTS.items()] + [(k, p, "text") for k, p in TEXT_PRODUCTS.items()]
    with ThreadPoolExecutor(8) as ex:
        for key, val, err in ex.map(get, items):
            if err:
                errors[key] = err
            else:
                raw[key] = val
    return raw, errors


def ingest(store: Store, raw: dict, now: pd.Timestamp, issue: pd.Timestamp) -> tuple[dict, dict]:
    """Parse + upsert. Returns (snapshot for publishing, parse errors)."""
    snap: dict = {"now": now, "issue": issue}
    errors: dict = {}

    def step(name, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            errors[name] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    # --- solar wind: L1 1-min -> bow shock hourly (stored, so history grows beyond 24h)
    def sw():
        mag = swpc.parse_rtsw_mag(raw["mag"])
        wind = swpc.parse_rtsw_wind(raw["wind"])
        minutes = swpc.solar_wind_minutes(mag, wind)
        dist = swpc.parse_ephemeris_distance(raw.get("ephem", []))
        hourly = swpc.hourly_at_bow_shock(minutes, now, dist)
        h = hourly.reset_index().rename(columns={"index": "time"})
        h["n_minutes"] = h["n_minutes"].astype(int)
        store.upsert("sw_hourly", h[["time", "bx", "by", "bz", "bt", "v", "n", "temp", "source", "n_minutes"]])
        snap["sw_minutes"] = minutes
        snap["l1_distance_km"] = dist
        last = minutes.dropna(subset=["bz"]).iloc[-1] if minutes["bz"].notna().any() else None
        lastp = minutes.dropna(subset=["v"]).iloc[-1] if minutes["v"].notna().any() else None
        snap["sw_now"] = {
            "time": minutes.index.max(), "source": minutes["source"].dropna().iloc[-1] if minutes["source"].notna().any() else None,
            "bz": None if last is None else float(last["bz"]), "by": None if last is None else float(last["by"]),
            "bt": None if last is None else float(last["bt"]), "speed": None if lastp is None else float(lastp["v"]),
            "density": None if lastp is None else float(lastp["n"]), "temperature": None if lastp is None else float(lastp["temp"]),
        }
    step("solar_wind", sw)

    def kp():
        k = swpc.parse_kp(raw["kp"]).reset_index().rename(columns={"index": "time"})
        store.upsert("kp", k[["time", "kp", "status"]])
        snap["kp_obs"] = swpc.parse_kp(raw["kp"])
        if "kp_1m" in raw:
            snap["kp_1m"] = swpc.parse_kp_1m(raw["kp_1m"])
    step("kp", kp)

    def kp_fc():
        fc = swpc.parse_kp_forecast(raw["kp_fc"])
        snap["noaa_kp_fc"] = fc
        rows = fc[fc["status"].isin(["predicted", "estimated"])].reset_index().rename(columns={"index": "bin_time"})
        rows["issue_time"] = issue
        store.upsert("noaa_kp_forecast", rows[["issue_time", "bin_time", "kp", "status"]].rename(columns={"kp": "kp_pred"}))
    step("noaa_kp_forecast", kp_fc)

    def geomag():
        g = noaa_text.parse_geomag_forecast(raw["geomag_fc"])
        if g:
            snap["noaa_geomag"] = g
            rows = pd.DataFrame({"issue_time": [g["issue_time"]] * 3, "day": g["days"], "lead_day": [1, 2, 3],
                                 "p_storm": g["p_storm"]})
            store.upsert("noaa_daily", rows)
    step("noaa_geomag", geomag)

    def xr():
        x = swpc.parse_xrays(raw["xrays"])
        snap["xrays"] = x
        lng = x["long"].dropna()
        snap["xray_now"] = {"time": lng.index.max(), "flux": float(lng.iloc[-1]), "class": flux_to_class(float(lng.iloc[-1])),
                            "max_24h": float(lng.max()), "max_24h_class": flux_to_class(float(lng.max())),
                            "r_scale_now": r_scale(float(lng.iloc[-1]))}
    step("xrays", xr)

    def fl():
        f = swpc.parse_flares(raw["flares"])
        snap["flares_7d"] = f
        store.upsert("flares", f[["peak_time", "begin_time", "end_time", "cls", "flux", "region"]])
    step("flares", fl)

    def pr():
        p = swpc.parse_protons(raw["protons"])
        v = float(p.dropna().iloc[-1]) if p.notna().any() else np.nan
        snap["protons"] = {"time": p.dropna().index.max() if p.notna().any() else None, "pfu_10mev": v,
                           "s_scale_now": s_scale(v), "max_24h": float(p.max()) if p.notna().any() else None}
        snap["protons_series"] = p
    step("protons", pr)

    def daily():
        d = noaa_text.parse_dsd(raw["dsd"]) if "dsd" in raw else pd.DataFrame()
        if "f107" in raw:
            f = swpc.parse_f107(raw["f107"])
            d = d.join(f.rename("f107_obs"), how="outer") if not d.empty else f.to_frame("f107_obs")
            d["f107"] = d.get("f107", pd.Series(index=d.index, dtype=float)).fillna(d["f107_obs"])
            d = d.drop(columns=["f107_obs"])
        d = d.reset_index().rename(columns={"index": "date"})
        cols = [c for c in ["date", "f107", "ssn", "ss_area", "new_regions"] if c in d]
        out = d[cols].copy()
        if "xray_bkg" not in out:
            out["xray_bkg"] = np.nan
        store.upsert("daily", out)
    step("daily", daily)

    def srs():
        issued, reg = noaa_text.parse_srs(raw["srs"])
        if issued is not None:
            s = noaa_text.srs_summary(reg)
            store.upsert("srs", pd.DataFrame([{"issue_time": issued, **s}]))
            snap["regions"] = reg
    step("srs", srs)

    def noaa_flare():
        sp = swpc.parse_solar_probabilities(raw["solar_prob"])
        snap["noaa_flare"] = sp
        latest = sp.sort_index().iloc[-1]
        store.upsert("flare_forecasts", pd.DataFrame([{
            "issue_time": issue, "source": "noaa", "model_version": "SWPC",
            "p_m": float(latest["p_m"]), "p_x": float(latest["p_x"])}]))
    step("noaa_flare", noaa_flare)

    for key in ("scales", "ovation", "forecast45", "dst"):
        def parse(k=key):
            if k == "scales":
                snap["scales"] = swpc.parse_noaa_scales(raw["scales"])
            elif k == "ovation":
                snap["ovation"] = swpc.parse_ovation(raw["ovation"])
            elif k == "forecast45":
                snap["forecast45"] = raw["forecast45"]
            elif k == "dst":
                d = pd.DataFrame(raw["dst"])
                snap["dst"] = pd.Series(pd.to_numeric(d["dst"], errors="coerce").to_numpy(),
                                        index=pd.to_datetime(d["time_tag"], utc=True))
        step(key, parse)
    if "three_day" in raw:
        snap["three_day_text"] = raw["three_day"]
    return snap, errors


def seed_from_dataset(store: Store, processed_dir) -> None:
    """Backfill history the live feeds don't reach back to (each table only when it's short).

    NOAA's live solar-wind file covers one day, but features look back up to 27 days
    (solar-rotation recurrence), so the store starts with NASA OMNI's recent months.
    """
    from pathlib import Path
    d = Path(processed_dir)
    cutoff = pd.Timestamp.now("UTC") - pd.Timedelta(days=150)
    if (d / "omni.parquet").exists():  # fill hours the live record doesn't have (OMNI lags ~3 weeks)
        om = pd.read_parquet(d / "omni.parquet")
        om = om[om.index >= cutoff].dropna(subset=["bz", "v"], how="all")
        have_t = set(store.read("SELECT time FROM sw_hourly WHERE time >= ?",
                                (cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"),))["time"])
        om = om[~om.index.strftime("%Y-%m-%dT%H:%M:%SZ").isin(have_t)]
        if len(om):
            sw = om[["bx", "by", "bz", "bt", "v", "n", "temp"]].copy()
            sw.index.name = "time"
            sw = sw.reset_index()
            sw["source"], sw["n_minutes"] = "OMNI", 60
            store.upsert("sw_hourly", sw)
            print(f"backfilled {len(sw)} hours of OMNI solar wind")
    have = store.count("daily")
    if have > 60 or not (d / "daily.parquet").exists():
        return
    daily = pd.read_parquet(d / "daily.parquet")
    daily = daily[daily.index >= cutoff].reset_index().rename(columns={"index": "date"})
    daily["xray_bkg"] = np.nan
    store.upsert("daily", daily[["date", "f107", "ssn", "ss_area", "new_regions", "xray_bkg"]])
    fl = pd.read_parquet(d / "flares.parquet")
    fl = fl[fl["peak_time"] >= cutoff]
    store.upsert("flares", fl[["peak_time", "begin_time", "end_time", "cls", "flux", "region"]].astype({"region": str}))
    if (d / "srs.parquet").exists():
        s = pd.read_parquet(d / "srs.parquet")
        s = s[s.index >= cutoff].reset_index()
        store.upsert("srs", s)
    k = pd.read_parquet(d / "kp3h.parquet")
    k = k[k.index >= cutoff].reset_index().rename(columns={"index": "time"})
    k["status"] = "definitive"
    store.upsert("kp", k[["time", "kp", "status"]])
    print(f"seeded store from dataset (since {cutoff.date()})")
