"""API contract (Pydantic). Used by the static JSON export *and* the FastAPI service,
so both always return the same shapes. Version: v1 — breaking changes get /v2/."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    family: str
    version: str | None
    kind: str | None = None


class StormHorizon(BaseModel):
    hours: int = Field(description="lead time; the window is (issued, issued + hours]")
    valid_until: datetime
    p_storm: float | None = Field(description="probability that Kp reaches >= 5- (G1) within the window")
    alert: bool | None = Field(description="yes/no call at the model's TSS-optimal threshold")
    kp_median: float | None = Field(description="median forecast of Kp in the 3-hour bin containing the window end")
    kp_p10: float | None = None
    kp_p90: float | None = None
    g_scale_median: int | None = None
    noaa_kp_max: float | None = Field(None, description="NOAA official max Kp over the same window")
    noaa_storm: bool | None = None


class StormForecast(BaseModel):
    issued: datetime
    status: str = Field(description="ok | degraded (stale inputs) | no-model")
    model: ModelInfo
    storm_threshold_kp: float = 4.67
    horizons: list[StormHorizon]
    kp_last: float | None = Field(description="last completed 3-hour Kp")
    kp_estimated_now: float | None = None
    g_scale_now: int | None = None
    inputs_age_hours: float | None = None
    solar_wind_source: str | None = None


class FlareForecast(BaseModel):
    issued: datetime
    window_hours: int = 24
    model: ModelInfo
    p_m: float | None = Field(description="P(M-class or larger flare in the next 24 h)")
    p_x: float | None = Field(description="P(X-class flare in the next 24 h)")
    noaa_p_m: float | None = None
    noaa_p_x: float | None = None
    xray_now_class: str | None = None
    flares_24h: dict | None = None
    status: str = "ok"


class DragPoint(BaseModel):
    time: datetime = Field(description="start of a 3-hour bin")
    kp: float | None
    kp_p10: float | None = None
    kp_p90: float | None = None
    ap: float | None = Field(description="3-hour ap equivalent of kp (input to NRLMSISE/JB2008-style density models)")
    source: str = Field(description="observed | solarstorm | noaa")


class DragInputs(BaseModel):
    """What an orbit propagator needs to model atmospheric drag (used by Kessler)."""
    issued: datetime
    kp_3h: list[DragPoint]
    ap_daily_forecast: list[dict] = Field(default_factory=list)
    f107_observed: float | None = None
    f107_81day_mean: float | None = None
    f107_forecast: list[dict] = Field(default_factory=list, description="NOAA/USAF 45-day F10.7 forecast")
    p_storm_24h: float | None = None
    notes: str = ""
