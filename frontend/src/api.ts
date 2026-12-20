// Typed access to the static JSON API published by the hourly pipeline.
export const API = "./api/v1/";
export const SWPC = "https://services.swpc.noaa.gov";
export const REPO = "https://github.com/divensiyal/solarstorm";

export type Horizon = {
  hours: number; valid_until: string; p_storm: number | null; alert: boolean | null;
  kp_median: number | null; kp_p10: number | null; kp_p90: number | null; g_scale_median: number | null;
  noaa_kp_max: number | null; noaa_storm: boolean | null;
};
export type StormForecast = {
  issued: string; status: string; model: { family: string; version: string | null; kind?: string | null };
  storm_threshold_kp: number; horizons: Horizon[]; kp_last: number | null; kp_estimated_now: number | null;
  g_scale_now: number | null; inputs_age_hours: number | null; solar_wind_source: string | null;
};
export type FlareForecast = {
  issued: string; model: { version: string | null }; p_m: number | null; p_x: number | null;
  noaa_p_m: number | null; noaa_p_x: number | null; xray_now_class: string | null;
  flares_24h: { C: number; M: number; X: number } | null; status: string;
};
export type Impact = { level: number; label: string; why: string; drivers: Record<string, number> };
export type Conditions = {
  updated: string;
  solar_wind: { time: string; source: string; bz: number; by: number; bt: number; speed: number; density: number;
    temperature: number; l1_to_earth_minutes: number | null;
    series: { t: string; bz: number | null; bt: number | null; v: number | null; n: number | null }[] };
  xray: { flux: number; class: string; max_24h: number; max_24h_class: string; r_scale_now: number;
    series: { t: string; long: number | null; short: number | null }[] };
  flares_7d: { peak: string; class: string; flux: number }[];
  protons: { pfu_10mev: number | null; s_scale_now: number };
  kp: { last: number | null; estimated_now: number | null; history: { t: string; kp: number }[];
    noaa_forecast: { t: string; kp: number; status: string }[] };
  dst_now: number | null;
  scales: { current: Record<string, number | null>; max_24h: Record<string, number | null>;
    outlook: { date: string; G: number | null; R_minor_prob: string | null; R_major_prob: string | null; S_prob: string | null }[] };
  impacts: { satellites: Impact; gps: Impact; radio: Impact; power_grids: Impact };
  aurora: { view_geomag_lat_now: number; view_geomag_lat_24h: number; note: string;
    places: { place: string; lat: number; lon: number; geomag_lat: number; kp_needed: number | null;
      possible_now: boolean; possible_24h: boolean }[];
    observation_time?: string; forecast_time?: string; north_points?: [number, number, number][] };
  satellite_exposure: { updated: string; on_orbit: number; below_600km_total: number; below_600km_working: number;
    below_600km_starlink: number; bands: { perigee_km: [number, number]; total: number; working: number; starlink: number; debris: number }[] } | null;
  regions: { region: number; location: string; area: number; mcintosh: string; n_spots: number; mag: string }[];
  images: Record<string, string>;
};
export type DragPoint = { time: string; kp: number | null; kp_p10: number | null; kp_p90: number | null; ap: number | null; source: string };
export type Drag = { issued: string; kp_3h: DragPoint[]; f107_observed: number | null; f107_81day_mean: number | null;
  f107_forecast: { date: string; value: number }[]; ap_daily_forecast: { date: string; value: number }[];
  p_storm_24h: number | null; notes: string };

export async function getJSON<T>(path: string, base = API): Promise<T> {
  const r = await fetch(base + path, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json() as Promise<T>;
}

export const pct = (p: number | null | undefined, digits = 0) =>
  p == null || Number.isNaN(p) ? "—" : p > 0 && p < 0.5 * 10 ** -(digits + 2) * 2 ? `<${(10 ** -digits).toString()}%` : `${(100 * p).toFixed(digits)}%`;
export const num = (x: number | null | undefined, d = 1) => (x == null || Number.isNaN(x) ? "—" : x.toFixed(d));

export function kpLabel(kp: number | null | undefined): string {
  if (kp == null) return "—";
  const b = Math.round(kp);
  const f = kp - b;
  return Math.abs(f) < 0.17 ? `${b}` : f > 0 ? `${b}+` : `${b}−`;
}
export function gScale(kp: number | null | undefined): number {
  if (kp == null) return 0;
  if (kp >= 9 - 1e-6) return 5;
  if (kp >= 7.67 - 1e-6) return 4;
  if (kp >= 6.67 - 1e-6) return 3;
  if (kp >= 5.67 - 1e-6) return 2;
  if (kp >= 4.67 - 1e-6) return 1;
  return 0;
}
export const G_NAMES = ["Below storm level", "G1 minor storm", "G2 moderate storm", "G3 strong storm", "G4 severe storm", "G5 extreme storm"];

export function timeAgo(iso: string | null | undefined): string {
  if (!iso) return "—";
  const m = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
  if (m < 1) return "just now";
  if (m < 60) return `${m} min ago`;
  const h = Math.round(m / 60);
  return h < 48 ? `${h} h ago` : `${Math.round(h / 24)} days ago`;
}
export const fmtUTC = (iso: string) => new Date(iso).toISOString().slice(0, 16).replace("T", " ") + " UTC";

// dipole geomagnetic latitude (same formula as physics.py)
export function geomagLat(lat: number, lon: number): number {
  const r = Math.PI / 180, plat = 80.8 * r, plon = -72.6 * r;
  const s = Math.sin(lat * r) * Math.sin(plat) + Math.cos(lat * r) * Math.cos(plat) * Math.cos(lon * r - plon);
  return Math.asin(Math.max(-1, Math.min(1, s))) / r;
}
export const kpNeededFor = (mlat: number) => Math.max(0, (58.5 - Math.abs(mlat)) / 2);
