import os

import pandas as pd
import pytest

from solarstorm.pipeline.store import Store

SATCAT = """OBJECT_NAME,OBJECT_ID,NORAD_CAT_ID,OBJECT_TYPE,OPS_STATUS_CODE,OWNER,LAUNCH_DATE,LAUNCH_SITE,DECAY_DATE,PERIOD,INCLINATION,APOGEE,PERIGEE,RCS,DATA_STATUS_CODE,ORBIT_CENTER,ORBIT_TYPE
STARLINK-1000,2020-001A,45000,PAY,+,US,2020-01-07,AFETR,,95.6,53.0,550,540,,,EA,ORB
ISS (ZARYA),1998-067A,25544,PAY,+,ISS,1998-11-20,TYMSC,,92.9,51.6,420,415,400,,EA,ORB
SOME DEB,1999-025XX,30000,DEB,,PRC,1999-05-10,TSC,,100.0,98.0,900,800,0.05,,EA,ORB
OLD R/B,1990-001B,20000,R/B,,CIS,1990-01-01,PKMTR,,105.0,82.0,1100,1050,5,,EA,ORB
DECAYED,1990-002A,20001,PAY,D,US,1990-01-01,AFETR,2000-01-01,90.0,28.0,300,200,,,EA,ORB
"""


class FakeClient:
    def satcat_csv(self):
        return SATCAT

    def close(self):
        pass


def _roundtrip(store: Store):
    df = pd.DataFrame({"time": pd.to_datetime(["2026-12-20 00:00", "2026-12-20 03:00"], utc=True), "kp": [3.0, 5.33],
                       "status": ["observed", "observed"]})
    store.upsert("kp", df)
    store.upsert("kp", df.assign(kp=[3.33, 5.67]))  # upsert updates, doesn't duplicate
    out = store.series_frame("kp")
    assert list(out["kp"]) == [3.33, 5.67] and store.count("kp") == 2
    assert store.read("SELECT kp FROM kp WHERE time >= ?", ("2026-12-20T01:00:00Z",))["kp"].tolist() == [5.67]


def test_sqlite_store(tmp_path):
    _roundtrip(Store(tmp_path / "s.sqlite"))


@pytest.mark.skipif(not os.environ.get("SOLARSTORM_TEST_PG"), reason="set SOLARSTORM_TEST_PG to a Postgres URL")
def test_postgres_store_and_migration(tmp_path):
    pg = Store(os.environ["SOLARSTORM_TEST_PG"])
    with pg.engine.begin() as c:
        c.exec_driver_sql("DROP SCHEMA IF EXISTS solarstorm CASCADE")
    pg = Store(os.environ["SOLARSTORM_TEST_PG"])
    _roundtrip(pg)
    lite = Store(tmp_path / "snap.sqlite")
    lite.upsert("flares", pd.DataFrame({"peak_time": ["2024-05-14T16:51:00Z"], "cls": ["X8.7"], "flux": [8.7e-4]}))
    assert pg.copy_from(lite)["flares"] == 1 and pg.count("flares") == 1


def test_exposure_reuses_overhead(tmp_path):
    pytest.importorskip("overhead.catalog")
    from solarstorm.pipeline.exposure import satellite_exposure
    store = Store(tmp_path / "s.sqlite")
    ex = satellite_exposure(store, client=FakeClient())
    assert ex["on_orbit"] == 4 and ex["below_600km_total"] == 2 and ex["below_600km_starlink"] == 1
    assert ex["below_600km_working"] == 2
    assert satellite_exposure(store, client=None) == ex  # cached for a day: no second download
