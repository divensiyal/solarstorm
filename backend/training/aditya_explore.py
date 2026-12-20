"""Aditya-L1 exploration: compare ISRO's L1 measurements with NOAA/NASA data.

ISRO's PRADAN portal (https://pradan.issdc.gov.in/al1) needs a free login, so files are
downloaded by hand into one folder, e.g. backend/data/aditya/. Then:

  python training/aditya_explore.py --inspect data/aditya        # print what's inside each file
  python training/aditya_explore.py data/aditya --processed data/processed

Writes reports/aditya_summary.json, which the hourly pipeline publishes and the
dashboard's "India's solar mission" page draws.

Comparisons
  * MAG Bz and ASPEX-SWIS speed vs NASA OMNI (NOAA/NASA L1 data shifted to Earth's bow
    shock): we find the time lag that best lines the two up (expected: tens of minutes,
    because OMNI is shifted to the bow shock and the spacecraft sit at different spots
    in their halo orbits) and report the correlation.
  * SoLEXS soft X-rays vs GOES flare peaks (NOAA's event list): same flares, two observatories.
Formats: CDF (in-situ payloads) via cdflib, FITS (X-ray/UV payloads) via astropy; columns
are discovered by name because levels/versions differ between releases.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solarstorm.config import ROOT  # noqa: E402

PAYLOADS = ("MAG", "SWIS", "STEPS", "ASPEX", "PAPA", "SOLEXS", "HEL1OS", "SUIT", "VELC")


def payload_of(name: str) -> str:
    up = name.upper()
    for p in PAYLOADS:
        if p in up:
            return "ASPEX-SWIS" if p in ("SWIS", "ASPEX") else p
    return "UNKNOWN"


# ------------------------------------------------------------------ readers
def read_cdf(path: Path) -> pd.DataFrame:
    import cdflib
    cdf = cdflib.CDF(str(path))
    info = cdf.cdf_info()
    names = list(info.zVariables) + list(info.rVariables)
    tvar = next((v for v in names if v.lower() in ("epoch", "time", "epoch_time")), None) or \
        next((v for v in names if "epoch" in v.lower() or "time" in v.lower()), None)
    if tvar is None:
        raise ValueError(f"no time variable in {path.name}: {names}")
    t = pd.to_datetime(cdflib.cdfepoch.to_datetime(cdf.varget(tvar)), utc=True)
    out = pd.DataFrame(index=t)
    for v in names:
        if v == tvar:
            continue
        try:
            arr = np.asarray(cdf.varget(v))
        except Exception:  # noqa: BLE001
            continue
        if arr.shape[:1] != (len(t),) or arr.dtype.kind not in "fiu":
            continue
        if arr.ndim == 1:
            out[v] = arr.astype(float)
        elif arr.ndim == 2 and arr.shape[1] <= 4:
            for i, ax in enumerate("xyzt"[: arr.shape[1]]):
                out[f"{v}_{ax}"] = arr[:, i].astype(float)
    out = out.replace([-1e31, -9999, -999, 9999, 99999], np.nan)
    return out.sort_index()


def read_fits_lightcurve(path: Path) -> pd.DataFrame:
    from astropy.io import fits
    with fits.open(path) as hd:
        for h in hd:
            if isinstance(h, fits.BinTableHDU):
                cols = [c.upper() for c in h.columns.names]
                if "TIME" not in cols:
                    continue
                tbl = h.data
                time = np.asarray(tbl["TIME"], float)
                hdr = h.header
                if time.max() > 1e9:  # unix seconds
                    t = pd.to_datetime(time, unit="s", utc=True)
                else:  # mission seconds since MJDREF (OGIP)
                    mjdref = float(hdr.get("MJDREFI", hdr.get("MJDREF", 40587))) + float(hdr.get("MJDREFF", 0))
                    t = pd.to_datetime((mjdref - 40587) * 86400 + time, unit="s", utc=True)
                rate = next((c for c in ("RATE", "COUNTS", "COUNT_RATE", "FLUX") if c in cols), None)
                if rate is None:
                    continue
                vals = np.asarray(tbl[rate], float)
                vals = vals.sum(axis=1) if vals.ndim == 2 else vals
                return pd.DataFrame({"rate": vals}, index=t).sort_index()
    raise ValueError(f"no light-curve table in {path.name}")


def read_any(path: Path) -> pd.DataFrame | None:
    suf = path.suffix.lower()
    if suf == ".cdf":
        return read_cdf(path)
    if suf in (".fits", ".fit", ".lc", ".gz") and "SUIT" not in path.name.upper():
        return read_fits_lightcurve(path)
    return None


def pick(df: pd.DataFrame, patterns: list[str]) -> pd.Series | None:
    for pat in patterns:
        for c in df.columns:
            if re.fullmatch(pat, c, flags=re.IGNORECASE):
                return df[c]
    return None


def best_lag(a: pd.Series, b: pd.Series, max_min: int = 120) -> tuple[int, float]:
    """Lag (minutes) to add to `a` that maximises its correlation with `b` (both 1-min)."""
    best = (0, -2.0)
    for lag in range(-max_min, max_min + 1, 2):
        s = a.shift(lag, freq="min")
        j = pd.concat([s, b], axis=1).dropna()
        if len(j) > 60:
            r = float(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1])
            if r > best[1]:
                best = (lag, r)
    return best


def inspect(folder: Path) -> None:
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        print(f"== {p.name}  ({payload_of(p.name)}, {p.stat().st_size / 1e6:.1f} MB)")
        try:
            if p.suffix.lower() == ".cdf":
                import cdflib
                info = cdflib.CDF(str(p)).cdf_info()
                print("   variables:", info.zVariables or info.rVariables)
            elif p.suffix.lower() in (".fits", ".fit", ".lc", ".gz"):
                from astropy.io import fits
                with fits.open(p) as hd:
                    for i, h in enumerate(hd):
                        cols = getattr(h, "columns", None)
                        print(f"   HDU{i} {type(h).__name__} {getattr(h, 'shape', '')} {cols.names if cols else ''}")
        except Exception as exc:  # noqa: BLE001
            print("   could not read:", exc)


def build(folder: Path, processed: Path) -> dict:
    files, frames = [], {}
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        try:
            df = read_any(p)
        except Exception as exc:  # noqa: BLE001
            print("skip", p.name, exc)
            continue
        if df is None or df.empty:
            continue
        pl = payload_of(p.name)
        frames.setdefault(pl, []).append(df)
        files.append({"name": p.name, "payload": pl, "level": "L2" if "L2" in p.name.upper() else "L1",
                      "rows": int(len(df)), "start": df.index.min().isoformat(), "end": df.index.max().isoformat()})
    data = {k: pd.concat(v).sort_index() for k, v in frames.items()}
    om = pd.read_parquet(processed / "omni.parquet")
    flares = pd.read_parquet(processed / "flares.parquet")
    comparisons, findings = [], []

    def series(name, source, s: pd.Series, every="10min"):
        s = s.dropna().resample(every).mean().dropna()
        return {"name": name, "source": source, "points": [[t.isoformat(), round(float(v), 4)] for t, v in s.items()]}

    if "MAG" in data:
        bz = pick(data["MAG"], [r".*bz.*gsm.*", r"b.*gsm.*_z", r".*bz.*", r"b.*_z"])
        if bz is not None:
            bz1 = bz.resample("1min").mean()
            win = om.loc[bz1.index.min().floor("1h"): bz1.index.max().ceil("1h"), "bz"]
            lag, r = best_lag(bz1, win.resample("1min").interpolate(limit=60))
            findings.append(f"MAG Bz lines up best with NASA OMNI when shifted by {lag:+d} min (r = {r:.2f}).")
            comparisons.append({"title": "Interplanetary magnetic field Bz", "unit": "nT",
                                "note": "Aditya-L1 MAG at L1 vs NASA OMNI (NOAA/NASA L1 data shifted to Earth's bow shock).",
                                "series": [series("Aditya-L1 MAG", "aditya", bz1), series("NASA OMNI", "noaa", win, "1h")]})
    if "ASPEX-SWIS" in data:
        v = pick(data["ASPEX-SWIS"], [r".*bulk.*speed.*", r".*speed.*", r".*velocity.*", r"v.*_mag", r"v"])
        if v is not None:
            v1 = v.resample("1min").mean()
            win = om.loc[v1.index.min().floor("1h"): v1.index.max().ceil("1h"), "v"]
            lag, r = best_lag(v1, win.resample("1min").interpolate(limit=60))
            findings.append(f"ASPEX-SWIS solar-wind speed vs OMNI: best lag {lag:+d} min, r = {r:.2f}.")
            comparisons.append({"title": "Solar-wind speed", "unit": "km/s",
                                "note": "Aditya-L1 ASPEX-SWIS vs NASA OMNI.",
                                "series": [series("Aditya-L1 SWIS", "aditya", v1), series("NASA OMNI", "noaa", win, "1h")]})
    if "SOLEXS" in data:
        lc = data["SOLEXS"]["rate"]
        f = flares[(flares.peak_time >= lc.index.min()) & (flares.peak_time <= lc.index.max())]
        big = f[f.flux >= 1e-5]
        findings.append(f"SoLEXS covers {len(f)} GOES flares in this window, {len(big)} of them M-class or stronger.")
        comparisons.append({"title": "Soft X-rays: SoLEXS vs GOES", "unit": "counts/s", "log": True,
                            "note": "SoLEXS count rate (blue). Orange marks each GOES flare peak, scaled to the SoLEXS axis.",
                            "series": [series("Aditya-L1 SoLEXS", "aditya", lc, "1min"),
                                       {"name": "GOES flare peaks", "source": "noaa", "kind": "bars",
                                        "points": [[t.isoformat(), float(lc.max())] for t in big.peak_time]}]})
    return {"generated": pd.Timestamp.now("UTC").isoformat(), "files": files, "comparisons": comparisons,
            "findings": findings}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=str(ROOT / "data" / "aditya"))
    ap.add_argument("--processed", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "reports" / "aditya_summary.json"))
    a = ap.parse_args()
    if a.inspect:
        inspect(Path(a.folder))
        return
    out = build(Path(a.folder), Path(a.processed))
    Path(a.out).write_text(json.dumps(out))
    print(f"wrote {a.out}: {len(out['files'])} files, {len(out['comparisons'])} comparisons")
    for f in out["findings"]:
        print(" -", f)


if __name__ == "__main__":
    main()
