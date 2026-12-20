"""How many satellites would feel a storm? — reuses Overhead's catalog library.

Storms heat the thermosphere, which swells and raises the drag felt by low satellites
(SpaceX lost 38 of 49 freshly launched Starlinks in a minor storm in February 2022).
Drag matters most below ~600 km. Overhead already downloads and enriches the CelesTrak
SATCAT (following CelesTrak's usage policy); we import its client and parser rather than
re-writing them, and refresh this summary at most once a day.

Overhead is imported from its repo (PYTHONPATH=<overhead>/backend in CI).
"""

from __future__ import annotations

import json

import pandas as pd

from .store import Store

BANDS = [(0, 400), (400, 600), (600, 1000), (1000, 2000)]


def summarize_satcat(sc: pd.DataFrame) -> dict:
    """sc: Overhead's enriched SATCAT (ON_ORBIT, PERIGEE, CATEGORY, IS_STARLINK columns)."""
    on = sc[sc["ON_ORBIT"] & sc["PERIGEE"].notna()]
    bands = []
    for lo, hi in BANDS:
        b = on[(on["PERIGEE"] >= lo) & (on["PERIGEE"] < hi)]
        bands.append({"perigee_km": [lo, hi], "total": int(len(b)),
                      "working": int((b["CATEGORY"] == "Working satellite").sum()),
                      "starlink": int(b["IS_STARLINK"].sum()),
                      "debris": int((b["CATEGORY"] == "Debris").sum())})
    low = on[on["PERIGEE"] < 600]
    return {"updated": pd.Timestamp.now("UTC").isoformat(), "source": "CelesTrak SATCAT via Overhead",
            "on_orbit": int(len(on)), "below_600km_total": int(len(low)),
            "below_600km_working": int((low["CATEGORY"] == "Working satellite").sum()),
            "below_600km_starlink": int(low["IS_STARLINK"].sum()), "bands": bands}


def satellite_exposure(store: Store, max_age_h: float = 24.0, client=None) -> dict | None:
    val, updated = store.get_meta("exposure")
    if val and updated is not None and pd.Timestamp.now("UTC") - updated < pd.Timedelta(hours=max_age_h):
        return json.loads(val)
    from overhead.catalog.celestrak import CelesTrakClient
    from overhead.catalog.satcat import enrich_satcat, parse_satcat_csv
    owns = client is None
    client = client or CelesTrakClient(user_agent="Solarstorm/1.0 (+https://github.com/divensiyal/solarstorm)")
    try:
        sc = enrich_satcat(parse_satcat_csv(client.satcat_csv()))
    finally:
        if owns:
            client.close()
    out = summarize_satcat(sc)
    store.set_meta("exposure", json.dumps(out))
    return out
