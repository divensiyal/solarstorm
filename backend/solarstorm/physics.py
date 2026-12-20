"""Space-physics helpers shared by training, the live pipeline and the API.

Every formula here is used in both the training path (NASA OMNI history) and the
serving path (NOAA real-time data), so the model sees identically built inputs.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0
L1_DISTANCE_KM = 1.5e6  # Sun-Earth L1 is ~1.5 million km sunward of Earth
BOW_SHOCK_KM = 13.0 * EARTH_RADIUS_KM  # typical bow-shock nose standoff (~13 Earth radii)
PROTON_MASS_KG = 1.6726e-27
STORM_KP = 4.67  # NOAA counts Kp 5- (4.67) and above as a G1 geomagnetic storm


# --------------------------------------------------------------------------- solar wind
def propagation_delay_s(speed_km_s, distance_km: float = L1_DISTANCE_KM):
    """Seconds for solar wind seen at L1 to reach Earth's bow shock (ballistic)."""
    speed = np.clip(np.asarray(speed_km_s, dtype=float), 200.0, 3000.0)
    return (distance_km - BOW_SHOCK_KM) / speed


def propagate_to_bow_shock(df: pd.DataFrame, speed_col: str = "v",
                           distance_km: float = L1_DISTANCE_KM) -> pd.DataFrame:
    """Re-time L1 measurements to when that plasma reaches the bow shock.

    NASA OMNI (our training data) is already time-shifted to the bow-shock nose,
    so real-time L1 data must be shifted the same way or the model would see
    inputs that are 30-60 minutes "early" compared with what it was trained on.
    """
    out = df.copy()
    speed = out[speed_col].interpolate(limit_direction="both").fillna(400.0)
    delay = pd.to_timedelta(propagation_delay_s(speed.to_numpy(), distance_km), unit="s")
    out.index = out.index + delay
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def dynamic_pressure_npa(n_cm3, v_km_s):
    """Solar wind ram pressure in nPa, including ~4% helium (OMNI convention)."""
    n = np.asarray(n_cm3, dtype=float)
    v = np.asarray(v_km_s, dtype=float)
    return 1.6726e-6 * 1.16 * n * v**2


def electric_field_mv_m(v_km_s, bz_nt):
    """Dawn-dusk interplanetary electric field Ey = -V*Bz (mV/m). Positive when Bz is south."""
    return -np.asarray(v_km_s, dtype=float) * np.asarray(bz_nt, dtype=float) * 1e-3


def clock_angle_rad(by_nt, bz_nt):
    """IMF clock angle in the GSM Y-Z plane: 0 = due north, pi = due south."""
    return np.arctan2(np.asarray(by_nt, dtype=float), np.asarray(bz_nt, dtype=float))


def newell_coupling(v_km_s, by_nt, bz_nt):
    """Newell et al. (2007) solar wind-magnetosphere coupling dPhi/dt.

    dPhi/dt = v^(4/3) * Bt^(2/3) * sin^(8/3)(theta/2)
    Large when the wind is fast and the field points strongly south.
    Returned in units of 1e3 (km/s)^(4/3) nT^(2/3) to keep numbers readable.
    """
    v = np.asarray(v_km_s, dtype=float)
    by = np.asarray(by_nt, dtype=float)
    bz = np.asarray(bz_nt, dtype=float)
    bt = np.sqrt(by**2 + bz**2)
    theta = clock_angle_rad(by, bz)
    return (np.abs(v) ** (4 / 3)) * (bt ** (2 / 3)) * (np.abs(np.sin(theta / 2)) ** (8 / 3)) / 1e3


def akasofu_epsilon_gw(v_km_s, b_nt, by_nt, bz_nt):
    """Akasofu epsilon parameter (energy input, GW): eps = v B^2 sin^4(theta/2) l0^2 / mu0."""
    mu0 = 4e-7 * math.pi
    l0 = 7 * EARTH_RADIUS_KM * 1e3
    v = np.asarray(v_km_s, dtype=float) * 1e3
    b = np.asarray(b_nt, dtype=float) * 1e-9
    theta = clock_angle_rad(by_nt, bz_nt)
    return v * b**2 * np.sin(theta / 2) ** 4 * l0**2 / mu0 / 1e9


# ------------------------------------------------------------------------------ Kp / Ap
_KP_AP = [  # (Kp decimal, ap) — the standard Bartels conversion table
    (0.0, 0), (0.33, 2), (0.67, 3), (1.0, 4), (1.33, 5), (1.67, 6), (2.0, 7), (2.33, 9),
    (2.67, 12), (3.0, 15), (3.33, 18), (3.67, 22), (4.0, 27), (4.33, 32), (4.67, 39),
    (5.0, 48), (5.33, 56), (5.67, 67), (6.0, 80), (6.33, 94), (6.67, 111), (7.0, 132),
    (7.33, 154), (7.67, 179), (8.0, 207), (8.33, 236), (8.67, 300), (9.0, 400),
]


def kp_to_ap(kp):
    """Convert Kp (0-9, decimal thirds) to the linear ap index used by drag models."""
    xs, ys = zip(*_KP_AP, strict=False)
    return np.interp(np.asarray(kp, dtype=float), xs, ys)


def kp_to_g_scale(kp: float | None) -> int:
    """NOAA G-scale (0-5) for a Kp value. 5-=G1, 6-=G2, 7-=G3, 8- and 9-=G4, 9o=G5."""
    if kp is None or (isinstance(kp, float) and math.isnan(kp)):
        return 0
    if kp >= 9.0 - 1e-6:
        return 5
    for g, thr in ((4, 7.67), (3, 6.67), (2, 5.67), (1, 4.67)):
        if kp >= thr - 1e-6:
            return g
    return 0


def kp_label(kp: float) -> str:
    """4.67 -> '5-', 5.0 -> '5o', 5.33 -> '5+'."""
    base = int(round(kp))
    frac = kp - base
    if abs(frac) < 0.17:
        return f"{base}o"
    return f"{base}+" if frac > 0 else f"{base}-"


# ---------------------------------------------------------------------- X-ray / flares
_CLASS_BASE = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}


def flux_to_class(flux_w_m2: float | None) -> str:
    """GOES 0.1-0.8 nm flux (W/m^2) -> flare class string like 'M2.3'."""
    if flux_w_m2 is None or not np.isfinite(flux_w_m2) or flux_w_m2 <= 0:
        return "—"
    for letter in ("X", "M", "C", "B", "A"):
        base = _CLASS_BASE[letter]
        if flux_w_m2 >= base:
            return f"{letter}{flux_w_m2 / base:.1f}"
    return f"A{flux_w_m2 / 1e-8:.1f}"


def class_to_flux(cls: str | None) -> float:
    """'M2.3' -> 2.3e-5 W/m^2. Unknown -> NaN."""
    if not cls or not isinstance(cls, str):
        return float("nan")
    cls = cls.strip().upper()
    if not cls or cls[0] not in _CLASS_BASE:
        return float("nan")
    try:
        mult = float(cls[1:]) if len(cls) > 1 else 1.0
    except ValueError:
        return float("nan")
    return _CLASS_BASE[cls[0]] * mult


def r_scale(xray_flux: float | None) -> int:
    """NOAA radio-blackout R-scale from peak 0.1-0.8 nm flux."""
    if xray_flux is None or not np.isfinite(xray_flux):
        return 0
    for r, thr in ((5, 2e-3), (4, 1e-3), (3, 1e-4), (2, 5e-5), (1, 1e-5)):
        if xray_flux >= thr:
            return r
    return 0


def s_scale(proton_pfu: float | None) -> int:
    """NOAA solar-radiation S-scale from >=10 MeV proton flux (pfu)."""
    if proton_pfu is None or not np.isfinite(proton_pfu):
        return 0
    for s, thr in ((5, 1e5), (4, 1e4), (3, 1e3), (2, 1e2), (1, 10)):
        if proton_pfu >= thr:
            return s
    return 0


# ------------------------------------------------------------------------------ aurora
GEOMAG_POLE_LAT = 80.8  # IGRF-14 dipole north pole, epoch 2025 (approximate)
GEOMAG_POLE_LON = -72.6


def geomagnetic_latitude(lat_deg: float, lon_deg: float) -> float:
    """Centred-dipole geomagnetic latitude for a geographic location (degrees)."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    plat, plon = math.radians(GEOMAG_POLE_LAT), math.radians(GEOMAG_POLE_LON)
    s = math.sin(lat) * math.sin(plat) + math.cos(lat) * math.cos(plat) * math.cos(lon - plon)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def auroral_oval_boundary(kp: float) -> float:
    """Approximate geomagnetic latitude of the oval's equatorward edge (overhead aurora).

    Linear fit commonly used for planning: ~66.5 deg at Kp 0 moving ~2 deg equatorward per Kp step.
    """
    return 66.5 - 2.0 * float(kp)


def aurora_view_latitude(kp: float) -> float:
    """Lowest geomagnetic latitude where aurora may be seen low on the poleward horizon.

    Aurora sits ~100-300 km up, so it is visible from roughly 8 degrees beyond the overhead edge.
    """
    return auroral_oval_boundary(kp) - 8.0
