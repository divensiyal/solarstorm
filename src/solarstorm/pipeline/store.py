"""SQLite store for everything the live system produces.

Why SQLite in a git branch? The hourly pipeline runs on GitHub Actions, which has no
persistent disk. Each run checks out the `data` branch, updates this one file and
force-pushes it back as a single commit — free, durable, inspectable, and the whole
forecast history lives inside the database (not in git history), so the repo never grows.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS sw_hourly (           -- solar wind, re-timed to the bow shock
    time TEXT PRIMARY KEY, bx REAL, by REAL, bz REAL, bt REAL, v REAL, n REAL, temp REAL,
    source TEXT, n_minutes INTEGER
);
CREATE TABLE IF NOT EXISTS kp (                  -- planetary Kp, one row per 3-hour bin start
    time TEXT PRIMARY KEY, kp REAL, status TEXT
);
CREATE TABLE IF NOT EXISTS flares (              -- GOES X-ray flares (true/unscaled flux)
    peak_time TEXT PRIMARY KEY, begin_time TEXT, end_time TEXT, cls TEXT, flux REAL, region TEXT
);
CREATE TABLE IF NOT EXISTS daily (               -- daily solar indices (F10.7, sunspots, ...)
    date TEXT PRIMARY KEY, f107 REAL, ssn REAL, ss_area REAL, new_regions REAL, xray_bkg REAL
);
CREATE TABLE IF NOT EXISTS storm_forecasts (     -- ours and NOAA's, same shape
    issue_time TEXT, source TEXT, model_version TEXT, horizon_h INTEGER,
    p_storm REAL, kp_pred REAL, kp_max_pred REAL,
    PRIMARY KEY (issue_time, source, horizon_h)
);
CREATE TABLE IF NOT EXISTS flare_forecasts (
    issue_time TEXT, source TEXT, model_version TEXT, p_m REAL, p_x REAL,
    PRIMARY KEY (issue_time, source)
);
CREATE TABLE IF NOT EXISTS alerts_sent (
    sent_time TEXT, chat_hash TEXT, kind TEXT, issue_time TEXT, PRIMARY KEY (chat_hash, kind, issue_time)
);
CREATE TABLE IF NOT EXISTS runs (
    run_time TEXT PRIMARY KEY, status TEXT, seconds REAL, detail TEXT
);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path)
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # ------------------------------------------------------------------ writes
    def upsert(self, table: str, df: pd.DataFrame) -> int:
        """Insert-or-replace rows. Timestamps are stored as ISO-8601 UTC strings."""
        if df is None or df.empty:
            return 0
        d = df.copy()
        for col in d.columns:
            if pd.api.types.is_datetime64_any_dtype(d[col]):
                d[col] = d[col].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        d = d.astype(object).where(pd.notna(d), None)
        cols = ",".join(d.columns)
        qs = ",".join("?" * len(d.columns))
        with self.conn() as c:
            c.executemany(f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({qs})",
                          d.itertuples(index=False, name=None))
        return len(d)

    def execute(self, sql: str, params=()):
        with self.conn() as c:
            c.execute(sql, params)

    # ------------------------------------------------------------------ reads
    def read(self, sql: str, params=(), parse_dates=None) -> pd.DataFrame:
        with self.conn() as c:
            df = pd.read_sql_query(sql, c, params=params)
        for col in parse_dates or []:
            if col in df:
                df[col] = pd.to_datetime(df[col], utc=True)
        return df

    def series_frame(self, table: str, time_col: str = "time", since: pd.Timestamp | None = None) -> pd.DataFrame:
        q = f"SELECT * FROM {table}"
        params: tuple = ()
        if since is not None:
            q += f" WHERE {time_col} >= ?"
            params = (since.strftime("%Y-%m-%dT%H:%M:%SZ"),)
        df = self.read(q, params, parse_dates=[time_col])
        return df.set_index(time_col).sort_index() if not df.empty else df
