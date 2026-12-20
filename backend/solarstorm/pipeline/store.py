"""Storage for everything the live system produces — PostgreSQL (Supabase) or SQLite.

Production uses the same Supabase PostgreSQL as Overhead, in its own `solarstorm`
schema (set SOLARSTORM_DATABASE_URL / DATABASE_URL). Without a database URL, the store
falls back to one SQLite file that the hourly GitHub Action keeps on the `data` branch,
so the system runs with zero accounts. SQLAlchemy Core hides the difference: the same
tables, the same SQL, a dialect-specific UPSERT.

Timestamps are stored as ISO-8601 UTC text ("2026-12-20T09:00:00Z"): sortable, portable
across both databases, and readable in any SQL console.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import sqlalchemy as sa

SCHEMA_NAME = "solarstorm"
metadata = sa.MetaData()
T, F, I = sa.Text, sa.Float, sa.Integer


def _table(name, *cols, pk):
    return sa.Table(name, metadata, *[sa.Column(c, t, primary_key=(c in pk)) for c, t in cols])


TABLES = {
    # solar wind re-timed to the bow shock, hourly (OMNI convention)
    "sw_hourly": _table("sw_hourly", ("time", T), ("bx", F), ("by", F), ("bz", F), ("bt", F), ("v", F), ("n", F),
                        ("temp", F), ("source", T), ("n_minutes", I), pk={"time"}),
    "kp": _table("kp", ("time", T), ("kp", F), ("status", T), pk={"time"}),  # 3-hour bins
    "flares": _table("flares", ("peak_time", T), ("begin_time", T), ("end_time", T), ("cls", T), ("flux", F),
                     ("region", T), pk={"peak_time"}),
    "daily": _table("daily", ("date", T), ("f107", F), ("ssn", F), ("ss_area", F), ("new_regions", F),
                    ("xray_bkg", F), pk={"date"}),
    "srs": _table("srs", ("issue_time", T), ("n_regions", F), ("total_area", F), ("max_area", F), ("n_gamma", F),
                  ("n_delta", F), ("max_spots", F), ("n_k_class", F), ("n_compact", F), ("max_extent", F),
                  pk={"issue_time"}),
    "storm_forecasts": _table("storm_forecasts", ("issue_time", T), ("source", T), ("model_version", T),
                              ("horizon_h", I), ("p_storm", F), ("yes", I), ("kp_pred", F), ("kp_lo", F),
                              ("kp_hi", F), ("kp_max_pred", F), pk={"issue_time", "source", "horizon_h"}),
    "noaa_kp_forecast": _table("noaa_kp_forecast", ("issue_time", T), ("bin_time", T), ("kp_pred", F),
                               ("status", T), pk={"issue_time", "bin_time"}),
    "noaa_daily": _table("noaa_daily", ("issue_time", T), ("day", T), ("lead_day", I), ("p_storm", F),
                         pk={"issue_time", "day"}),
    "flare_forecasts": _table("flare_forecasts", ("issue_time", T), ("source", T), ("model_version", T),
                              ("p_m", F), ("p_x", F), pk={"issue_time", "source"}),
    "runs": _table("runs", ("run_time", T), ("status", T), ("seconds", F), ("detail", T), pk={"run_time"}),
    "meta": _table("meta", ("key", T), ("value", T), ("updated", T), pk={"key"}),
}


def normalize_db_url(url: str) -> str:
    """Accept the postgres:// URL Supabase shows and select the psycopg 3 driver (as Overhead does)."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


class Store:
    def __init__(self, target: str | Path):
        """target: a SQLAlchemy/Postgres URL, or a path to a SQLite file."""
        target = str(target)
        if "://" in target:
            self.url = normalize_db_url(target)
        else:
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            self.url = f"sqlite:///{target}"
        self.is_pg = self.url.startswith("postgresql")
        kw = dict(pool_pre_ping=True, pool_size=2, max_overflow=1, pool_recycle=300,
                  connect_args={"connect_timeout": 15}) if self.is_pg else {}
        self.engine = sa.create_engine(self.url, **kw)
        if self.is_pg:
            @sa.event.listens_for(self.engine, "connect")
            def _search_path(dbapi_conn, _rec):  # keep our tables out of Overhead's public schema
                with dbapi_conn.cursor() as cur:
                    cur.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA_NAME}")
                    cur.execute(f"SET search_path TO {SCHEMA_NAME}, public")
                dbapi_conn.commit()
        metadata.create_all(self.engine)

    @property
    def kind(self) -> str:
        return "postgres" if self.is_pg else "sqlite"

    # ------------------------------------------------------------------ writes
    def upsert(self, table: str, df: pd.DataFrame) -> int:
        """Insert-or-update rows by primary key."""
        if df is None or df.empty:
            return 0
        tbl = TABLES[table]
        d = df[[c for c in df.columns if c in tbl.c]].copy()
        for col in d.columns:
            if pd.api.types.is_datetime64_any_dtype(d[col]):
                d[col] = d[col].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        d = d.astype(object).where(pd.notna(d), None)
        rows = [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in d.to_dict("records")]
        pk = [c.name for c in tbl.primary_key.columns]
        if self.is_pg:
            from sqlalchemy.dialects.postgresql import insert
        else:
            from sqlalchemy.dialects.sqlite import insert
        with self.engine.begin() as conn:
            for i in range(0, len(rows), 1000):
                chunk = rows[i:i + 1000]
                stmt = insert(tbl).values(chunk)
                upd = {c: stmt.excluded[c] for c in chunk[0] if c not in pk}
                stmt = stmt.on_conflict_do_update(index_elements=pk, set_=upd) if upd else stmt.on_conflict_do_nothing()
                conn.execute(stmt)
        return len(rows)

    # ------------------------------------------------------------------ reads
    def read(self, sql: str, params=(), parse_dates=None) -> pd.DataFrame:
        """Run a SELECT. '?' placeholders are accepted for brevity."""
        if isinstance(params, (tuple, list)):
            names = iter(range(len(params)))
            sql = re.sub(r"\?", lambda _m: f":p{next(names)}", sql)
            params = {f"p{i}": v for i, v in enumerate(params)}
        with self.engine.connect() as conn:
            df = pd.read_sql_query(sa.text(sql), conn, params=params)
        for col in parse_dates or []:
            if col in df:
                df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601")
        return df

    def series_frame(self, table: str, time_col: str = "time", since: pd.Timestamp | None = None) -> pd.DataFrame:
        q = f"SELECT * FROM {table}"
        params: tuple = ()
        if since is not None:
            q += f" WHERE {time_col} >= ?"
            params = (since.strftime("%Y-%m-%dT%H:%M:%SZ"),)
        df = self.read(q + f" ORDER BY {time_col}", params, parse_dates=[time_col])
        return df.set_index(time_col).sort_index() if not df.empty else df

    def count(self, table: str) -> int:
        return int(self.read(f"SELECT COUNT(*) AS n FROM {table}")["n"].iloc[0])

    def get_meta(self, key: str) -> tuple[str | None, pd.Timestamp | None]:
        df = self.read("SELECT value, updated FROM meta WHERE key = ?", (key,))
        if df.empty:
            return None, None
        return df["value"].iloc[0], pd.Timestamp(df["updated"].iloc[0])

    def set_meta(self, key: str, value: str) -> None:
        self.upsert("meta", pd.DataFrame([{"key": key, "value": value,
                                           "updated": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}]))

    def copy_from(self, other: Store) -> dict:
        """One-time migration (e.g. SQLite snapshot -> Supabase when DATABASE_URL is first set)."""
        moved = {}
        for name in TABLES:
            df = other.read(f"SELECT * FROM {name}")
            moved[name] = self.upsert(name, df)
        return moved
