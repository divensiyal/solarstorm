"""Central configuration. Everything can be overridden with SOLARSTORM_* env vars."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]  # the backend/ folder

HORIZONS_H: tuple[int, ...] = (3, 6, 12, 24)  # storm forecast lead times (hours)
FLARE_WINDOW_H = 24  # flare forecast window (hours)
STORM_KP = 4.67  # Kp 5- and above = G1 (NOAA convention)
MODEL_FAMILY_STORM = "storm"
MODEL_FAMILY_FLARE = "flare"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SOLARSTORM_", env_file=".env", extra="ignore")

    # Supabase/PostgreSQL (shared with Overhead, own schema). Empty -> SQLite file below.
    database_url: str = Field("", validation_alias=AliasChoices("SOLARSTORM_DATABASE_URL", "DATABASE_URL"))
    data_dir: Path = ROOT / "data"
    store_path: Path = ROOT / "data" / "store" / "solarstorm.sqlite"
    models_dir: Path = ROOT / "models"
    publish_dir: Path = ROOT / "site"
    swpc_base: str = "https://services.swpc.noaa.gov"
    swpc_ftp: str = "https://ftp.swpc.noaa.gov/pub"
    omni_base: str = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"
    http_timeout_s: float = 60.0
    site_url: str = "https://divensiyal.github.io/solarstorm"
    alert_probability: float = 0.5  # default Telegram alert threshold for P(storm within 24h)


    @property
    def store_target(self) -> str:
        return self.database_url.strip() or str(self.store_path)


settings = Settings()
