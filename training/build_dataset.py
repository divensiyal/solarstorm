"""Download and assemble the historical training/benchmark dataset.

Runs on GitHub Actions (which has open internet) and writes tidy Parquet files:
  omni.parquet               hourly solar wind at the bow shock + Kp, Dst, F10.7 (NASA OMNI2, 1995-)
  kp3h.parquet               Kp per 3-hour bin
  daily.parquet              daily F10.7, sunspot number/area, flare counts (NOAA DSD + OMNI)
  flares.parquet             every GOES X-ray flare since 1996 (true/unscaled flux)
  srs.parquet                daily sunspot-region complexity summary (NOAA SRS)
  noaa_rsga.parquet          NOAA's official daily flare probabilities (RSGA, 1996-)
  noaa_kp_forecast.parquet   NOAA's official 3-hourly Kp forecasts (3-day forecast, 2022-)
  noaa_geomag.parquet        NOAA's official daily storm probabilities (geomag forecast, 2022-)

Usage: python training/build_dataset.py --out data/processed --raw data/raw
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarstorm.sources import noaa_text, omni  # noqa: E402

OMNI = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"
FTP = "ftp://ftp.swpc.noaa.gov/pub"
NCEI = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports"
UA = {"User-Agent": "solarstorm-dataset/1.0 (+https://github.com/divensiyal/solarstorm)"}


def fetch(url: str, cache: Path, refresh: bool = False) -> bytes | None:
    """Download with an on-disk cache (re-used across CI runs via actions/cache)."""
    path = cache / re.sub(r"[^A-Za-z0-9._-]", "_", url.split("://", 1)[1])
    if path.exists() and not refresh and path.stat().st_size > 0:
        return path.read_bytes()
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA) if url.startswith("http") else url
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return data
        except Exception as exc:  # noqa: BLE001
            err = exc
    print(f"  ! {url}: {err}")
    return None


def listing(url: str, cache: Path, pattern: str) -> list[str]:
    data = fetch(url, cache, refresh=True)
    if not data:
        return []
    text = data.decode("latin-1")
    if url.startswith("ftp"):
        names = [ln.split()[-1] for ln in text.splitlines() if ln.strip()]
    else:
        names = re.findall(r'href="([^"?/][^"]*)"', text)
    return sorted({n for n in names if re.fullmatch(pattern, n)})


def tar_texts(blob: bytes | None) -> list[tuple[str, str]]:
    if not blob:
        return []
    out = []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile():
                f = tf.extractfile(m)
                if f:
                    out.append((m.name, f.read().decode("latin-1")))
    return out


def pmap(fn, items, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def build(out: Path, raw: Path, first_year: int, last_year: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    years = list(range(first_year, last_year + 1))
    archive_years = [y for y in years if y >= 1996]

    # ---------------------------------------------------------------- OMNI
    print("OMNI2 hourly ...")
    frames = []
    for y in years:
        blob = fetch(f"{OMNI}/omni2_{y}.dat", raw, refresh=(y >= last_year - 1))
        if blob:
            frames.append(omni.parse_omni2(blob.decode("latin-1")))
    om = pd.concat(frames).sort_index()
    om = om[~om.index.duplicated(keep="last")]
    om.to_parquet(out / "omni.parquet")
    omni.kp_3h_from_omni(om).to_frame().to_parquet(out / "kp3h.parquet")
    print(f"  {len(om):,} hours {om.index.min()} -> {om.index.max()}")

    # ---------------------------------------------------------------- warehouse tarballs (1996 - last full year)
    print("SWPC warehouse: events, SRS, RSGA, DSD ...")

    def warehouse(y):
        res = {}
        for prod in ("events", "SRS", "RSGA"):
            res[prod] = tar_texts(fetch(f"{FTP}/warehouse/{y}/{y}_{prod}.tar.gz", raw))
        dsd = fetch(f"{FTP}/warehouse/{y}/{y}_DSD.txt", raw)
        res["DSD"] = dsd.decode("latin-1") if dsd else ""
        return y, res
    wh = dict(pmap(warehouse, archive_years, workers=4))

    # current year (not yet in the warehouse): live directories + NCEI monthly folders
    cur = last_year
    cur_events = []
    for name in listing(f"{FTP}/indices/events/", raw, rf"{cur}\d{{4}}events\.txt"):
        cur_events.append(name)
    ev_texts = pmap(lambda n: (n, (fetch(f"{FTP}/indices/events/{n}", raw) or b"").decode("latin-1")), cur_events)

    def ncei_month_files(product: str, year: int, pattern: str):
        files = []
        for mm in listing(f"{NCEI}/{product}/{year}/", raw, r"\d{2}/"):
            for n in listing(f"{NCEI}/{product}/{year}/{mm}", raw, pattern):
                files.append(f"{NCEI}/{product}/{year}/{mm}{n}")
        return files
    cur_srs = ncei_month_files("solar_region_summaries", cur, r".*SRS.*\.txt")
    cur_rsga = ncei_month_files("reports_solar_geophysical_activity", cur, r".*RSGA.*\.txt")
    srs_texts_cur = pmap(lambda u: (u, (fetch(u, raw) or b"").decode("latin-1")), cur_srs)
    rsga_texts_cur = pmap(lambda u: (u, (fetch(u, raw) or b"").decode("latin-1")), cur_rsga)

    # ---------------------------------------------------------------- flares
    ev_frames = [noaa_text.parse_events(t) for y in wh for _, t in wh[y]["events"]]
    ev_frames += [noaa_text.parse_events(t) for _, t in ev_texts]
    flares = pd.concat([f for f in ev_frames if not f.empty], ignore_index=True)
    flares = flares.sort_values("peak_time").drop_duplicates(["peak_time", "cls"], keep="last")
    flares.to_parquet(out / "flares.parquet")
    print(f"  flares: {len(flares):,}  (M+: {(flares.flux >= 1e-5).sum():,}, X: {(flares.flux >= 1e-4).sum():,})"
          f"  coverage to {flares.peak_time.max()}")

    # ---------------------------------------------------------------- SRS
    srs_rows = []
    for _, text in [x for y in wh for x in wh[y]["SRS"]] + srs_texts_cur:
        issued, reg = noaa_text.parse_srs(text)
        if issued is not None:
            srs_rows.append({"issue_time": issued, **noaa_text.srs_summary(reg)})
    srs = pd.DataFrame(srs_rows).drop_duplicates("issue_time").set_index("issue_time").sort_index()
    srs.to_parquet(out / "srs.parquet")
    print(f"  SRS days: {len(srs):,}")

    # ---------------------------------------------------------------- RSGA (NOAA flare probabilities)
    rs = []
    for _, text in [x for y in wh for x in wh[y]["RSGA"]] + rsga_texts_cur:
        r = noaa_text.parse_rsga(text)
        if r:
            rs.append({"issue_time": r["issue_time"], "p_m_d1": r["p_m"][0], "p_x_d1": r["p_x"][0],
                       "mid_minor_d1": r["mid_minor"][0], "mid_major_d1": r["mid_major"][0]})
    rsga = pd.DataFrame(rs).drop_duplicates("issue_time").set_index("issue_time").sort_index()
    rsga.to_parquet(out / "noaa_rsga.parquet")
    print(f"  RSGA: {len(rsga):,}")

    # ---------------------------------------------------------------- DSD daily indices
    dsd_texts = [wh[y]["DSD"] for y in wh if wh[y]["DSD"]]
    for q in listing(f"{FTP}/indices/old_indices/", raw, rf"{cur}Q\dD?_DSD\.txt|{cur}Q\d_DSD\.txt"):
        blob = fetch(f"{FTP}/indices/old_indices/{q}", raw, refresh=True)
        if blob:
            dsd_texts.append(blob.decode("latin-1"))
    blob = fetch(f"{FTP}/indices/DSD.txt", raw, refresh=True)
    if blob:
        dsd_texts.append(blob.decode("latin-1"))
    dsd = pd.concat([noaa_text.parse_dsd(t) for t in dsd_texts if t])
    dsd = dsd[~dsd.index.duplicated(keep="last")].sort_index()
    od = omni.daily_from_omni(om).rename(columns={"f107": "f107_omni", "ssn": "ssn_omni"})
    daily = dsd.join(od, how="outer")
    daily["f107"] = daily["f107"].fillna(daily["f107_omni"])
    daily["ssn"] = daily["ssn"].fillna(daily["ssn_omni"])
    daily = daily.drop(columns=["f107_omni", "ssn_omni"])
    daily.to_parquet(out / "daily.parquet")
    print(f"  daily: {len(daily):,} days")

    # ---------------------------------------------------------------- NOAA storm forecasts (NCEI, 2022-)
    print("NOAA 3-day & geomagnetic forecasts (NCEI) ...")
    kp_rows, gm_rows = [], []
    for y in range(max(2022, first_year), last_year + 1):
        tdf = ncei_month_files("3day_forecast", y, r".*\.txt")
        gmf = ncei_month_files("geomag_forecast", y, r".*\.txt")
        for _, text in pmap(lambda u: (u, (fetch(u, raw) or b"").decode("latin-1")), tdf):
            issued, kp = noaa_text.parse_three_day_forecast(text)
            if issued is not None and not kp.empty:
                kp["issue_time"] = issued
                kp_rows.append(kp)
        for _, text in pmap(lambda u: (u, (fetch(u, raw) or b"").decode("latin-1")), gmf):
            g = noaa_text.parse_geomag_forecast(text)
            if g:
                for i in range(3):
                    gm_rows.append({"issue_time": g["issue_time"], "day": g["days"][i], "lead_day": i + 1,
                                    "p_storm": g["p_storm"][i], "p_active": g["active"][i]})
                if not g["kp"].empty:
                    k = g["kp"].copy()
                    k["issue_time"] = g["issue_time"]
                    kp_rows.append(k)
    if kp_rows:
        kpf = pd.concat(kp_rows, ignore_index=True).drop_duplicates(["issue_time", "bin_time"])
        kpf.to_parquet(out / "noaa_kp_forecast.parquet")
        print(f"  NOAA Kp forecasts: {kpf.issue_time.nunique():,} issues")
    if gm_rows:
        gm = pd.DataFrame(gm_rows).drop_duplicates(["issue_time", "lead_day"])
        gm.to_parquet(out / "noaa_geomag.parquet")
        print(f"  NOAA geomag probabilities: {gm.issue_time.nunique():,} issues")
    print("done ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--first-year", type=int, default=1995)
    ap.add_argument("--last-year", type=int, default=pd.Timestamp.utcnow().year)
    a = ap.parse_args()
    build(Path(a.out), Path(a.raw), a.first_year, a.last_year)
