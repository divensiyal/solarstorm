"""Step 4: verify every past forecast against what actually happened.

A storm forecast issued at t for horizon h becomes verifiable once NOAA has published
Kp for every 3-hour bin overlapping (t, t+h]. We score Solarstorm, NOAA's official
forecast and a persistence baseline on exactly the same set of issue times.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import HORIZONS_H, STORM_KP
from ..models.evaluate import binary_report, brier, contingency
from ..targets import kp_to_hourly
from .store import Store

# long-run fraction of windows containing a storm (1995-2026), used when no report is available
CLIMATOLOGY = {3: 0.0365, 6: 0.0485, 12: 0.0691, 24: 0.1043}


def _climatology(h: int) -> float:
    """Training-period storm rate from the evaluation report, else the long-run rate."""
    import json

    from ..config import ROOT
    p = ROOT / "reports" / "storm_latest.json"
    try:
        return float(json.loads(p.read_text())["horizons"][str(h)]["climatology_rate_train"])
    except Exception:  # noqa: BLE001
        return CLIMATOLOGY.get(h, 0.1)


def _kp(store: Store) -> pd.Series:
    k = store.series_frame("kp")
    return k["kp"].dropna() if not k.empty else pd.Series(dtype=float)


def verify_storms(store: Store) -> pd.DataFrame:
    fc = store.read("SELECT * FROM storm_forecasts", parse_dates=["issue_time"])
    kp3 = _kp(store)
    if fc.empty or kp3.empty:
        return pd.DataFrame()
    kp_h = kp_to_hourly(kp3)
    last_end = kp3.index.max() + pd.Timedelta(hours=3)
    fc["end"] = fc["issue_time"] + pd.to_timedelta(fc["horizon_h"], unit="h")
    fc = fc[fc["end"] <= last_end].copy()
    if fc.empty:
        return fc
    obs_max, obs_end = [], []
    for t, h in zip(fc["issue_time"], fc["horizon_h"], strict=False):
        w = kp_h.reindex(pd.date_range(t, t + pd.Timedelta(hours=int(h) - 1), freq="1h"))
        obs_max.append(w.max() if w.notna().all() else np.nan)
        obs_end.append(w.iloc[-1] if w.notna().all() else np.nan)
    fc["kp_obs_max"], fc["kp_obs_end"] = obs_max, obs_end
    fc = fc.dropna(subset=["kp_obs_max"])
    fc["y"] = (fc["kp_obs_max"] >= STORM_KP - 1e-6).astype(int)
    return fc


def _persistence(store: Store, issues: pd.Series) -> pd.Series:
    kp3 = _kp(store)
    last_bin = pd.DatetimeIndex(issues).floor("3h") - pd.Timedelta(hours=3)
    return pd.Series(kp3.reindex(last_bin).to_numpy(), index=issues.index)


def live_scorecard(store: Store) -> dict:
    v = verify_storms(store)
    out: dict = {"storm": {}, "flare": {}, "n_verified": int(len(v))}
    if not v.empty:
        out["period"] = [v["issue_time"].min().isoformat(), v["issue_time"].max().isoformat()]
        for h in HORIZONS_H:
            vh = v[v["horizon_h"] == h]
            ours = vh[vh["source"] == "solarstorm"].set_index("issue_time")
            noaa = vh[vh["source"] == "noaa"].set_index("issue_time")
            common = ours.index.intersection(noaa.index)
            row: dict = {"n": int(len(common)), "events": int(ours.loc[common, "y"].sum()) if len(common) else 0}
            if len(common) >= 5:
                y = ours.loc[common, "y"].to_numpy()
                kp_end = ours.loc[common, "kp_obs_end"].to_numpy()
                pers_kp = _persistence(store, pd.Series(common, index=common)).to_numpy()
                for name, frame, yhat in (
                    ("solarstorm", ours.loc[common], ours.loc[common, "yes"].to_numpy().astype(bool)),
                    ("noaa", noaa.loc[common], noaa.loc[common, "yes"].to_numpy().astype(bool)),
                    ("persistence", None, np.nan_to_num(pers_kp, nan=0) >= STORM_KP - 1e-6),
                ):
                    c = contingency(y, yhat)
                    r = {"pod": c.pod, "far": c.far, "tss": c.tss, "hss": c.hss, "hits": c.hits,
                         "misses": c.misses, "false_alarms": c.false_alarms, "correct_negatives": c.correct_negatives}
                    if frame is not None:
                        r["kp_mae"] = float(np.nanmean(np.abs(frame["kp_pred"].to_numpy() - kp_end)))
                        r["brier"] = brier(y, frame["p_storm"].to_numpy())
                    else:
                        r["kp_mae"] = float(np.nanmean(np.abs(pers_kp - kp_end)))
                    row[name] = r
                ref = np.full(len(y), _climatology(h))
                row["solarstorm"]["bss_climatology"] = float(1 - row["solarstorm"]["brier"] / max(brier(y, ref), 1e-9))
            out["storm"][str(h)] = row
        # recent timeline for charts: our 24h probability vs what happened
        t24 = v[(v["horizon_h"] == 24)].pivot_table(index="issue_time", columns="source", values="p_storm")
        y24 = v[(v["horizon_h"] == 24) & (v["source"] == "solarstorm")].set_index("issue_time")["y"]
        tl = t24.join(y24.rename("observed"), how="left").tail(24 * 14)
        out["timeline_24h"] = [{"t": i.isoformat(), **{k: (None if pd.isna(x) else float(x)) for k, x in r.items()}}
                               for i, r in tl.iterrows()]
        k3 = v[(v["horizon_h"] == 3)].pivot_table(index="issue_time", columns="source", values="kp_pred")
        ko = v[(v["horizon_h"] == 3) & (v["source"] == "solarstorm")].set_index("issue_time")["kp_obs_end"]
        kk = k3.join(ko.rename("observed"), how="left").tail(24 * 14)
        out["timeline_kp_3h"] = [{"t": i.isoformat(), **{k: (None if pd.isna(x) else float(x)) for k, x in r.items()}}
                                 for i, r in kk.iterrows()]
    # flares
    ff = store.read("SELECT * FROM flare_forecasts", parse_dates=["issue_time"])
    fl = store.read("SELECT peak_time, flux FROM flares", parse_dates=["peak_time"])
    if not ff.empty and not fl.empty:
        horizon_end = pd.Timestamp.now('UTC') - pd.Timedelta(hours=2)
        ff = ff[ff["issue_time"] + pd.Timedelta(hours=24) <= horizon_end].copy()
        ym, yx = [], []
        for t in ff["issue_time"]:
            w = fl[(fl["peak_time"] > t) & (fl["peak_time"] <= t + pd.Timedelta(hours=24))]
            ym.append(int((w["flux"] >= 1e-5).any()))
            yx.append(int((w["flux"] >= 1e-4).any()))
        ff["y_m"], ff["y_x"] = ym, yx
        for src in ("solarstorm", "noaa"):
            s = ff[ff["source"] == src]
            if len(s) >= 5:
                out["flare"][src] = {"n": int(len(s)), "m": binary_report(s["y_m"], s["p_m"]),
                                     "x": binary_report(s["y_x"], s["p_x"])}
    return out
