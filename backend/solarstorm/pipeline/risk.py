"""Turn raw conditions + forecasts into plain-language impact levels.

Levels: 0 Low, 1 Elevated, 2 High, 3 Severe. Drivers follow the NOAA space-weather scales:
  G (geomagnetic storms, from Kp)   -> power grids, satellite drag/charging, GPS, aurora
  S (radiation storms, >=10 MeV protons) -> satellite electronics, polar HF radio, astronauts
  R (radio blackouts, X-ray flares) -> sunlit-side HF radio and GPS errors
"""

from __future__ import annotations

from ..physics import aurora_view_latitude, geomagnetic_latitude, kp_to_g_scale

LABELS = ["Low", "Elevated", "High", "Severe"]


def _lvl(g=0, s=0, r=0, gmap=(0, 1, 2, 2, 3, 3), smap=(0, 1, 2, 3, 3, 3), rmap=(0, 1, 1, 2, 3, 3)):
    return max(gmap[g], smap[s], rmap[r])


def impact_levels(kp_now: float | None, kp_24h_max: float | None, s_now: int, r_now: int,
                  p_storm_24h: float | None) -> dict:
    g_now = kp_to_g_scale(kp_now)
    g_fc = kp_to_g_scale(kp_24h_max)
    g = max(g_now, g_fc)
    out = {}
    sat = _lvl(g=g, s=s_now)
    out["satellites"] = {
        "level": sat, "label": LABELS[sat],
        "why": ("Storm heating swells the upper atmosphere, raising drag on low-orbit satellites; "
                "energetic particles can charge and upset electronics." if sat else
                "Quiet: normal drag and radiation environment."),
        "drivers": {"G": g, "S": s_now}}
    gps = _lvl(g=g, r=r_now, gmap=(0, 1, 1, 2, 3, 3))
    out["gps"] = {
        "level": gps, "label": LABELS[gps],
        "why": ("Storms and flares disturb the ionosphere, adding position errors and scintillation "
                "(loss of lock), especially near the equator after sunset and at high latitudes." if gps else
                "Ionosphere near normal: typical GNSS accuracy."),
        "drivers": {"G": g, "R": r_now}}
    hf = _lvl(s=s_now, r=r_now, smap=(0, 1, 2, 2, 3, 3), rmap=(0, 1, 2, 3, 3, 3))
    out["radio"] = {
        "level": hf, "label": LABELS[hf],
        "why": ("Flare X-rays black out HF radio on the sunlit side; solar protons absorb HF "
                "over the polar caps (aviation routes)." if hf else "HF radio propagation normal."),
        "drivers": {"R": r_now, "S": s_now}}
    grid = _lvl(g=g, gmap=(0, 1, 1, 2, 3, 3))
    out["power_grids"] = {
        "level": grid, "label": LABELS[grid],
        "why": ("Rapid geomagnetic changes drive currents in long power lines and pipelines (GICs), "
                "stressing transformers at high latitudes." if grid else "No significant induced currents expected."),
        "drivers": {"G": g}}
    out["summary"] = {"g_now": g_now, "g_forecast_24h": g_fc, "s_now": s_now, "r_now": r_now,
                      "p_storm_24h": p_storm_24h}
    return out


PLACES = [  # interesting viewing spots for an Indian audience + reference cities
    ("Hanle, Ladakh", 32.78, 78.96),
    ("Srinagar", 34.08, 74.80),
    ("Delhi", 28.61, 77.21),
    ("Bengaluru", 12.97, 77.59),
    ("Tromsø, Norway", 69.65, 18.96),
    ("Reykjavík", 64.15, -21.94),
    ("Fairbanks, Alaska", 64.84, -147.72),
    ("London", 51.51, -0.13),
    ("New York", 40.71, -74.01),
]


def aurora_outlook(kp_now: float | None, kp_24h_max: float | None) -> dict:
    """Where aurora might be visible now and in the next 24h (dipole approximation)."""
    kp_now = kp_now or 0.0
    kp_fc = max(kp_now, kp_24h_max or 0.0)
    rows = []
    for name, lat, lon in PLACES:
        mlat = geomagnetic_latitude(lat, lon)
        need = max(0.0, (66.5 - 8.0 - abs(mlat)) / 2.0)  # Kp needed for horizon view (see physics.py)
        rows.append({"place": name, "lat": lat, "lon": lon, "geomag_lat": round(mlat, 1),
                     "kp_needed": round(need, 1) if need <= 9 else None,
                     "possible_now": kp_now >= need, "possible_24h": kp_fc >= need})
    return {"view_geomag_lat_now": round(aurora_view_latitude(kp_now), 1),
            "view_geomag_lat_24h": round(aurora_view_latitude(kp_fc), 1), "places": rows,
            "note": ("Low-latitude sightings (e.g. Ladakh in May and Oct 2024) needed extreme storms "
                     "(Kp 8-9, Dst below -300 nT) and show as red glows low on the northern horizon.")}
