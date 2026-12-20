"""Parsers are tested against real payloads captured from NOAA/NASA (tests/fixtures)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solarstorm.sources import noaa_text, omni, swpc

FX = Path(__file__).parent / "fixtures"


def load(name):
    p = FX / name
    return json.loads(p.read_text()) if name.endswith(".json") else p.read_text()


def test_rtsw_uses_only_active_spacecraft():
    mag = swpc.parse_rtsw_mag(load("rtsw_mag_1m.json"))
    wind = swpc.parse_rtsw_wind(load("rtsw_wind_1m.json"))
    assert set(mag["source"]) == {"SOLAR1"} and set(wind["source"]) == {"SOLAR1"}
    assert mag.index.is_monotonic_increasing and not mag.index.has_duplicates
    assert wind["v"].between(200, 1500).all()


def test_hourly_bow_shock_only_completed_hours():
    mag = swpc.parse_rtsw_mag(load("rtsw_mag_1m.json"))
    wind = swpc.parse_rtsw_wind(load("rtsw_wind_1m.json"))
    minutes = swpc.solar_wind_minutes(mag, wind)
    now = minutes.index.max()
    hourly = swpc.hourly_at_bow_shock(minutes, now)
    assert hourly.index.max() <= now.floor("1h") - pd.Timedelta(hours=1)
    assert {"bz", "v", "n", "n_minutes"} <= set(hourly.columns)


def test_ephemeris_distance_near_l1():
    d = swpc.parse_ephemeris_distance(load("rtsw_ephemerides_1h.json"))
    assert 1.2e6 < d < 1.7e6


def test_kp_products():
    kp = swpc.parse_kp(load("noaa-planetary-k-index.json"))
    assert kp["kp"].between(0, 9).all() and (kp.index.hour % 3 == 0).all()
    fc = swpc.parse_kp_forecast(load("noaa-planetary-k-index-forecast.json"))
    assert {"observed", "estimated", "predicted"} >= set(fc["status"])
    # NOAA labels 4.67 (5-) as G1 — our storm threshold must agree
    g1 = fc[fc["noaa_scale"] == "G1"]["kp"]
    assert g1.empty or g1.min() >= 4.67 - 1e-9


def test_xrays_flares_protons():
    x = swpc.parse_xrays(load("xrays-1-day.json"))
    assert (x["long"].dropna() > 0).all()
    fl = swpc.parse_flares(load("xray-flares-7-day.json"))
    assert fl["flux"].gt(0).all() and fl["peak_time"].is_monotonic_increasing
    p = swpc.parse_protons(load("integral-protons-1-day.json"))
    assert (p.dropna() >= 0).all()


def test_noaa_flare_probabilities_and_scales():
    sp = swpc.parse_solar_probabilities(load("solar_probabilities.json"))
    assert sp["p_m"].between(0, 1).all()
    sc = swpc.parse_noaa_scales(load("noaa-scales.json"))
    assert set(sc["current"]) == {"R", "S", "G"} and len(sc["outlook"]) == 3


def test_ovation_lookup():
    ov = swpc.parse_ovation(load("ovation_aurora_latest.json"))
    assert ov["prob"].max() > 0
    assert swpc.aurora_at(ov, 70, 20) >= 0


def test_f107():
    f = swpc.parse_f107(load("f107_cm_flux.json"))
    assert f.between(50, 400).all()


def test_events_scaling_and_parsing():
    ev = noaa_text.parse_events(load("2024_events_20240507events.txt"))
    assert len(ev) > 5
    m26 = ev[ev["cls"] == "M2.6"].iloc[0]
    assert m26["obs"] == "G16" and np.isclose(m26["flux"], 2.6e-5)  # GOES-16: no rescale
    assert m26["peak_time"] == pd.Timestamp("2024-05-07 00:58", tz="UTC")
    old = noaa_text.parse_events("""2019 events
:Date: 2018 01 02
1234 +     0100   0110      0120  G15  5   XRA  1-8A      C7.0    1.0E-03   2699
""")
    assert np.isclose(old["flux"].iloc[0], 1e-5)  # C7.0 / 0.7 -> M1.0 (true flux)


def test_dsd_formats_across_decades():
    for f in ("1997_DSD.txt", "2024_DSD.txt", "2026Q3_DSD.txt", "daily-solar-indices.txt"):
        d = noaa_text.parse_dsd(load(f))
        assert len(d) >= 28, f
        assert d["f107"].between(50, 400).all(), f
    d24 = noaa_text.parse_dsd(load("2024_DSD.txt"))
    assert d24.loc["2024-01-01", "flares_m"] == 2


def test_srs():
    issued, reg = noaa_text.parse_srs(load("2024_SRS_20240510SRS.txt"))
    assert issued == pd.Timestamp("2024-05-10 00:30", tz="UTC")
    s = noaa_text.srs_summary(reg)
    assert s["n_delta"] == 1 and s["n_gamma"] == 2 and s["max_area"] == 1090
    issued97, reg97 = noaa_text.parse_srs(load("1997_SRS_19970519SRS.txt"))
    assert issued97 is not None and len(reg97) == 2


def test_rsga_both_eras():
    r = noaa_text.parse_rsga(load("2024_RSGA_20240510RSGA.txt"))
    assert r["p_m"] == [0.95, 0.95, 0.95] and r["p_x"][0] == 0.75
    assert r["mid_major"][0] == 0.55
    r97 = noaa_text.parse_rsga(load("1997_RSGA_19970512RSGA.txt"))
    assert r97["p_m"][0] == 0.10


def test_three_day_and_geomag_forecast():
    issued, kp = noaa_text.parse_three_day_forecast(load("3-day-forecast.txt"))
    assert issued == pd.Timestamp("2026-12-19 12:30", tz="UTC") and len(kp) == 24
    assert kp["kp_pred"].max() == 5.0
    g = noaa_text.parse_geomag_forecast(load("3-day-geomag-forecast.txt"))
    assert g["p_storm"][1] == pytest.approx(0.55)  # 35 + 15 + 5
    assert len(g["kp"]) == 24


def test_omni_parse():
    df = omni.parse_omni2(load("omni2_2024_head.dat"))
    assert df.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert df["v"].between(200, 1200).all()
    assert set(np.round(df["kp"].dropna() * 3) / 3) == set(df["kp"].dropna())
    kp3 = omni.kp_3h_from_omni(df)
    assert (kp3.index.hour % 3 == 0).all()
