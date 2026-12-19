"""Parsers for NOAA SWPC text products.

The same parser handles the archived copy (SWPC FTP warehouse / NCEI) and the live
copy (services.swpc.noaa.gov/text/...), so historical NOAA forecasts used in the
benchmark and live ones archived by the pipeline go through identical code.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def _issued(text: str) -> pd.Timestamp | None:
    """':Issued: 2026 Dec 19 1230 UTC' -> Timestamp."""
    m = re.search(r":Issued:\s*(\d{4})\s+(\w{3})\s+(\d{1,2})\s+(\d{4})", text)
    if not m:
        return None
    y, mon, d, hm = m.groups()
    return pd.Timestamp(datetime(int(y), MONTHS[mon.lower()], int(d), int(hm[:2]), int(hm[2:]),
                                 tzinfo=timezone.utc))


def _day_labels_to_dates(labels: list[str], issued: pd.Timestamp) -> list[pd.Timestamp]:
    """['Dec 19', 'Dec 20', 'Jan 01'] -> dates, handling the year rollover."""
    out = []
    for lab in labels:
        mon, day = lab.split()
        dt = pd.Timestamp(datetime(issued.year, MONTHS[mon.lower()[:3]], int(day), tzinfo=timezone.utc))
        if dt < issued.normalize() - pd.Timedelta(days=200):
            dt = dt.replace(year=issued.year + 1)
        elif dt > issued.normalize() + pd.Timedelta(days=200):
            dt = dt.replace(year=issued.year - 1)
        out.append(dt)
    return out


# ------------------------------------------------------------------ events (flares)
_XRA = re.compile(
    r"^\s*(\d{3,5})\s*\+?\s+(\S+)\s+(\S+)\s+(\S+)\s+(G\d{1,2}|GOE\S*|\S+)\s+\S+\s+XRA\s+1-8A\s+"
    r"([ABCMX]\d+(?:\.\d+)?)\s*(\S+)?\s*(\d{4,5})?", re.IGNORECASE)


def _hhmm(token: str):
    digits = re.sub(r"\D", "", token or "")
    return (int(digits[:2]), int(digits[2:4])) if len(digits) >= 4 else None


def parse_events(text: str, date: pd.Timestamp | None = None) -> pd.DataFrame:
    """X-ray flare (XRA 1-8A) lines from an 'Edited Events' file.

    Fluxes from GOES-8..15 were scaled by 0.7 at the time; NOAA has since removed that
    scaling (GOES-16+ report true flux). We divide old values by 0.7 so that "M1" means
    the same physical flux across the 30-year record (an old 'C7.5' is really ~M1.1).
    """
    if date is None:
        m = re.search(r":Date:\s*(\d{4})\s+(\d{2})\s+(\d{2})", text) or \
            re.search(r"EVENTS FOR (\d{4}) (\w{3}) (\d{1,2})", text, re.IGNORECASE)
        if not m:
            return pd.DataFrame()
        y, mo, d = m.groups()
        mo = int(mo) if mo.isdigit() else MONTHS[mo.lower()[:3]]
        date = pd.Timestamp(datetime(int(y), mo, int(d), tzinfo=timezone.utc))
    rows = []
    for line in text.splitlines():
        mm = _XRA.match(line)
        if not mm:
            continue
        _, beg, mx, end, obs, cls, _integ, reg = mm.groups()
        b, p, e = _hhmm(beg), _hhmm(mx), _hhmm(end)
        if p is None:
            p = b
        if p is None:
            continue
        begin_t = date + timedelta(hours=b[0], minutes=b[1]) if b else pd.NaT
        peak_t = date + timedelta(hours=p[0], minutes=p[1])
        if b and peak_t < begin_t:
            peak_t += timedelta(days=1)
        end_t = date + timedelta(hours=e[0], minutes=e[1]) if e else pd.NaT
        if e and end_t < (begin_t if b else peak_t):
            end_t += timedelta(days=1)
        letter, mult = cls[0].upper(), float(cls[1:])
        flux = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}[letter] * mult
        sat = re.sub(r"\D", "", obs)
        if sat and int(sat) < 16:
            flux /= 0.7
        rows.append({"begin_time": begin_t, "peak_time": peak_t, "end_time": end_t,
                     "cls": cls.upper(), "flux": flux, "obs": obs, "region": reg})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ DSD (daily solar data)
def parse_dsd(text: str) -> pd.DataFrame:
    """Daily Solar Data: F10.7, sunspot number/area, new regions, daily flare counts."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 15 or not re.fullmatch(r"\d{4}", parts[0]) or line.lstrip().startswith(("#", ":")):
            continue
        try:
            y, mo, d = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue

        def num(tok):
            try:
                v = float(tok)
                return np.nan if v in (-999, -1) else v
            except ValueError:
                return np.nan
        rows.append({"date": pd.Timestamp(datetime(y, mo, d, tzinfo=timezone.utc)),
                     "f107": num(parts[3]), "ssn": num(parts[4]), "ss_area": num(parts[5]),
                     "new_regions": num(parts[6]),
                     "flares_c": num(parts[9]), "flares_m": num(parts[10]), "flares_x": num(parts[11])})
    df = pd.DataFrame(rows)
    return df.drop_duplicates("date", keep="last").set_index("date").sort_index() if not df.empty else df


# ------------------------------------------------------------------ SRS (sunspot regions)
_SRS_ROW = re.compile(r"^\s*(\d{4,5})\s+([NS]\d{2}[EW]\d{2})\s+(\d{3})\s+(\d{4})\s+(\w{3})\s+(\d+)\s+(\d+)\s+([\w-]+)")


def parse_srs(text: str) -> tuple[pd.Timestamp | None, pd.DataFrame]:
    """Returns (issue time, regions table) from a Solar Region Summary."""
    issued = _issued(text)
    if issued is None:
        m = re.search(r"ISSUED AT (\d{4})Z ON (\d{1,2}) (\w{3}) (\d{4})", text, re.IGNORECASE)
        if m:
            hm, d, mon, y = m.groups()
            issued = pd.Timestamp(datetime(int(y), MONTHS[mon.lower()], int(d), int(hm[:2]), int(hm[2:]),
                                           tzinfo=timezone.utc))
    rows = []
    in_sec1 = False
    for line in text.splitlines():
        u = line.upper()
        if u.startswith("I.") and "REGIONS WITH SUNSPOTS" in u:
            in_sec1 = True
            continue
        if u.startswith("IA.") or u.startswith("II."):
            in_sec1 = False
        if in_sec1:
            m = _SRS_ROW.match(line)
            if m:
                nmbr, loc, lo, area, z, ll, nn, mag = m.groups()
                rows.append({"region": int(nmbr), "location": loc, "area": int(area), "mcintosh": z.upper(),
                             "extent": int(ll), "n_spots": int(nn), "mag": mag.upper()})
    return issued, pd.DataFrame(rows)


def srs_summary(regions: pd.DataFrame) -> dict:
    """Disk-wide sunspot complexity features (the strongest flare predictors).

    Delta spots (opposite polarities squeezed in one penumbra) and large asymmetric
    'k' penumbrae in McIntosh classes Dkc/Ekc/Fkc produce most big flares.
    """
    if regions is None or regions.empty:
        return {"n_regions": 0, "total_area": 0, "max_area": 0, "n_gamma": 0, "n_delta": 0,
                "max_spots": 0, "n_k_class": 0, "n_compact": 0, "max_extent": 0}
    mag = regions["mag"].fillna("")
    mc = regions["mcintosh"].fillna("XXX")
    return {
        "n_regions": int(len(regions)),
        "total_area": float(regions["area"].sum()),
        "max_area": float(regions["area"].max()),
        "n_gamma": int(mag.str.contains("GAMMA").sum()),
        "n_delta": int(mag.str.contains("DELTA").sum()),
        "max_spots": int(regions["n_spots"].max()),
        "n_k_class": int(mc.str[1].isin(["K"]).sum()),
        "n_compact": int(mc.str[2].isin(["C"]).sum()),
        "max_extent": int(regions["extent"].max()),
    }


# ------------------------------------------------------------------ RSGA (NOAA flare probabilities)
def parse_rsga(text: str) -> dict | None:
    """NOAA's daily 'Report and Forecast': flare and geomagnetic probabilities for days 1-3."""
    issued = _issued(text)
    if issued is None:
        m = re.search(r"ISSUED AT (\d{4})Z ON (\d{1,2}) (\w{3}) (\d{4})", text, re.IGNORECASE)
        if not m:
            return None
        hm, d, mon, y = m.groups()
        issued = pd.Timestamp(datetime(int(y), MONTHS[mon.lower()], int(d), int(hm[:2]), int(hm[2:]),
                                       tzinfo=timezone.utc))
    out: dict = {"issue_time": issued}

    def probs(label: str, block: str | None = None):
        src = text
        if block is not None:
            i = text.upper().find(block)
            src = text[i:] if i >= 0 else ""
        m = re.search(rf"^\s*{label}\s+(\d+)/(\d+)/(\d+)", src, re.IGNORECASE | re.MULTILINE)
        return [int(x) / 100 for x in m.groups()] if m else [np.nan] * 3
    out["p_m"] = probs("CLASS M")
    out["p_x"] = probs("CLASS X")
    out["p_proton"] = probs("PROTON")
    out["mid_minor"] = probs("MINOR STORM", "MIDDLE LATITUDES")
    out["mid_major"] = probs("MAJOR-SEVERE STORM", "MIDDLE LATITUDES")
    return out


# ------------------------------------------------------------------ 3-day forecast / geomag forecast
_BIN = re.compile(r"^\s*(\d{2})-(\d{2})UT\s+(.*)$")


def _kp_breakdown(text: str, issued: pd.Timestamp) -> pd.DataFrame:
    """The 'NOAA Kp index breakdown/forecast' table -> rows (bin_time, kp_pred)."""
    lines = text.splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        if re.search(r"NOAA Kp index (breakdown|forecast)", line, re.IGNORECASE):
            header_idx = i
            break
    if header_idx is None:
        return pd.DataFrame(columns=["bin_time", "kp_pred"])
    day_line = next((ln for ln in lines[header_idx + 1:header_idx + 4] if re.search(r"[A-Z][a-z]{2}\s+\d{1,2}", ln)), "")
    labels = re.findall(r"([A-Z][a-z]{2}\s+\d{1,2})", day_line)
    days = _day_labels_to_dates(labels, issued)
    rows = []
    for line in lines[header_idx + 1:header_idx + 14]:
        m = _BIN.match(line)
        if not m:
            continue
        h0 = int(m.group(1))
        vals = re.findall(r"(\d+(?:\.\d+)?)(?:\s*\(G\d\))?", m.group(3))
        for day, v in zip(days, vals):
            rows.append({"bin_time": day + pd.Timedelta(hours=h0), "kp_pred": float(v)})
    return pd.DataFrame(rows)


def parse_three_day_forecast(text: str) -> tuple[pd.Timestamp | None, pd.DataFrame]:
    issued = _issued(text)
    if issued is None:
        return None, pd.DataFrame()
    return issued, _kp_breakdown(text, issued)


def parse_geomag_forecast(text: str) -> dict | None:
    """'Geomagnetic Forecast' (issued 22:05 UT): category probabilities for days 1-3.

    P(Kp >= 5 that UT day) = Minor + Moderate + Strong-Extreme, since the categories
    are exclusive (they sum to <= 100 with the remainder being quiet/unsettled).
    """
    issued = _issued(text)
    if issued is None:
        return None
    out: dict = {"issue_time": issued}
    for key, label in (("active", "Active"), ("minor", "Minor storm"), ("moderate", "Moderate storm"),
                       ("strong", "Strong-Extreme storm")):
        m = re.search(rf"^\s*{label}\s+(\d+)/(\d+)/(\d+)", text, re.IGNORECASE | re.MULTILINE)
        out[key] = [int(x) / 100 for x in m.groups()] if m else [np.nan] * 3
    out["p_storm"] = [np.nansum([out["minor"][i], out["moderate"][i], out["strong"][i]])
                      if not np.isnan(out["minor"][i]) else np.nan for i in range(3)]
    out["days"] = [issued.normalize() + pd.Timedelta(days=i + 1) for i in range(3)]
    out["kp"] = _kp_breakdown(text, issued)
    return out
