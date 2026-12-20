"""Telegram bot: subscriptions + storm alerts, run every 10 minutes on GitHub Actions.

No server needed: each run long-polls Telegram's getUpdates for new commands, answers
them, then checks the latest published forecast and alerts subscribers whose personal
threshold is crossed. State (subscribers, cooldowns, update offset) is encrypted with a
key derived from the bot token and committed to the `botstate` branch, so chat IDs are
never readable in the public repo.

Commands: /start /stop /status /forecast /threshold <percent> /location <lat> <lon>
          /flares on|off /help
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from pathlib import Path

import httpx
import pandas as pd

from ..config import settings
from ..physics import geomagnetic_latitude, kp_label

G_TEXT = {0: "below storm level", 1: "G1 minor", 2: "G2 moderate", 3: "G3 strong", 4: "G4 severe", 5: "G5 extreme"}


# ---------------------------------------------------------------- encrypted state
def _fernet(token: str):
    from cryptography.fernet import Fernet
    key = base64.urlsafe_b64encode(hashlib.sha256(("solarstorm-state:" + token).encode()).digest())
    return Fernet(key)


def load_state(path: Path, token: str) -> dict:
    if path.exists() and path.stat().st_size:
        try:
            return json.loads(_fernet(token).decrypt(path.read_bytes()))
        except Exception:  # noqa: BLE001  (token rotated -> start fresh)
            print("state could not be decrypted; starting fresh")
    return {"offset": 0, "subscribers": {}}


def save_state(path: Path, token: str, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_fernet(token).encrypt(json.dumps(state).encode()))


# ---------------------------------------------------------------- Telegram API
class Telegram:
    def __init__(self, token: str):
        self.base = f"https://api.telegram.org/bot{token}"

    def updates(self, offset: int) -> list[dict]:
        r = httpx.get(f"{self.base}/getUpdates", params={"offset": offset, "timeout": 0}, timeout=30)
        r.raise_for_status()
        return r.json().get("result", [])

    def send(self, chat_id, text: str) -> bool:
        r = httpx.post(f"{self.base}/sendMessage", timeout=30,
                       json={"chat_id": chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True})
        if r.status_code == 403:  # user blocked the bot
            return False
        return r.is_success


# ---------------------------------------------------------------- forecast access
def fetch_latest(site_url: str) -> dict:
    out = {}
    for key in ("storm", "flare", "conditions"):
        try:
            r = httpx.get(f"{site_url}/api/v1/{key}/latest.json", timeout=30)
            r.raise_for_status()
            out[key] = r.json()
        except Exception as exc:  # noqa: BLE001
            print(f"could not fetch {key}: {exc}")
    return out


def _pct(p) -> str:
    return "—" if p is None else f"{100 * p:.0f}%"


def forecast_text(data: dict, sub: dict | None = None) -> str:
    s = data.get("storm", {})
    hz = {h["hours"]: h for h in s.get("horizons", [])}
    lines = ["<b>☀️ Solarstorm forecast</b>", f"Issued {s.get('issued', '?')[:16].replace('T', ' ')} UTC"]
    kp = s.get("kp_estimated_now") or s.get("kp_last")
    if kp is not None:
        lines.append(f"Kp now ≈ {kp_label(kp)} ({G_TEXT.get(s.get('g_scale_now') or 0)})")
    lines.append("\n<b>Chance of a geomagnetic storm (Kp ≥ 5)</b>")
    for h in (3, 6, 12, 24):
        x = hz.get(h, {})
        noaa = " · NOAA: storm" if x.get("noaa_storm") else ""
        lines.append(f"next {h:>2} h: <b>{_pct(x.get('p_storm'))}</b>  (Kp ~{x.get('kp_median') or '—'}){noaa}")
    f = data.get("flare", {})
    if f:
        lines.append(f"\n<b>Solar flares, next 24 h</b>\nM-class: {_pct(f.get('p_m'))} · X-class: {_pct(f.get('p_x'))}"
                     f" · X-rays now: {f.get('xray_now_class') or '—'}")
    if sub and sub.get("lat") is not None and kp is not None:
        mlat = abs(geomagnetic_latitude(sub["lat"], sub["lon"]))
        need = max(0.0, (58.5 - mlat) / 2)
        lines.append(f"\nAt your location aurora needs Kp ≈ {need:.0f}+ (geomagnetic latitude {mlat:.0f}°).")
    lines.append(f"\n{settings.site_url}")
    return "\n".join(lines)


HELP = ("<b>Solarstorm alerts</b> — space-weather forecasts from an ML model, checked against NOAA.\n\n"
        "/status — current forecast\n/threshold 40 — alert me when storm chance in 24 h ≥ 40% (default 50)\n"
        "/location 32.8 79.0 — personalise aurora visibility\n/flares on — also alert on big flares\n"
        "/stop — unsubscribe\n\nForecasts update hourly. Not an official warning service: see swpc.noaa.gov.")


def handle_command(state: dict, chat_id: str, text: str, data: dict) -> str | None:
    subs = state["subscribers"]
    parts = text.strip().split()
    cmd = parts[0].split("@")[0].lower() if parts else ""
    sub = subs.get(chat_id)
    if cmd == "/start":
        subs[chat_id] = sub or {"threshold": settings.alert_probability, "flares": False,
                                "joined": pd.Timestamp.now("UTC").isoformat()}
        return "✅ Subscribed! You'll get an alert when a geomagnetic storm becomes likely.\n\n" + HELP
    if cmd == "/stop":
        subs.pop(chat_id, None)
        return "Unsubscribed. Send /start any time to come back."
    if cmd in ("/status", "/forecast"):
        return forecast_text(data, sub)
    if cmd == "/threshold":
        try:
            v = float(parts[1].rstrip("%"))
            v = v / 100 if v > 1 else v
            if not 0.05 <= v <= 0.95:
                raise ValueError
        except (IndexError, ValueError):
            return "Usage: /threshold 40   (percent, between 5 and 95)"
        subs.setdefault(chat_id, {"flares": False, "joined": pd.Timestamp.now("UTC").isoformat()})["threshold"] = v
        return f"Alert threshold set to {v:.0%} chance of a storm within 24 h."
    if cmd == "/location":
        try:
            lat, lon = float(parts[1]), float(parts[2])
            assert -90 <= lat <= 90 and -180 <= lon <= 360
        except (IndexError, ValueError, AssertionError):
            return "Usage: /location 32.8 79.0   (latitude longitude, decimal degrees)"
        s = subs.setdefault(chat_id, {"threshold": settings.alert_probability, "flares": False})
        s["lat"], s["lon"] = round(lat, 1), round(lon, 1)  # coarse on purpose
        mlat = abs(geomagnetic_latitude(lat, lon))
        return f"Saved (rounded). Your geomagnetic latitude is {mlat:.0f}°; aurora needs roughly Kp {max(0, (58.5 - mlat) / 2):.0f}+."
    if cmd == "/flares":
        on = len(parts) > 1 and parts[1].lower() in ("on", "yes", "1")
        subs.setdefault(chat_id, {"threshold": settings.alert_probability})["flares"] = on
        return f"Flare alerts {'on' if on else 'off'}."
    if cmd in ("/help", "/about"):
        return HELP
    return None


def alerts_for(sub: dict, data: dict, now: pd.Timestamp) -> list[tuple[str, str]]:
    """Return [(kind, message)] that this subscriber should get now (with cooldowns)."""
    out = []
    s = data.get("storm", {})
    hz = {h["hours"]: h for h in s.get("horizons", [])}
    p24 = (hz.get(24) or {}).get("p_storm")
    thr = sub.get("threshold", settings.alert_probability)

    def cooled(key, hours):
        last = sub.get(key)
        return last is None or now - pd.Timestamp(last) >= pd.Timedelta(hours=hours)
    if p24 is not None and p24 >= thr and (cooled("last_watch", 12) or p24 - sub.get("last_watch_p", 0) >= 0.2):
        out.append(("watch", f"⚠️ <b>Storm watch</b>: {p24:.0%} chance of a geomagnetic storm (Kp ≥ 5) in the next 24 h."
                             f"\nExpected Kp in 24 h: ~{(hz.get(24) or {}).get('kp_median', '—')}"))
        sub["last_watch"], sub["last_watch_p"] = now.isoformat(), p24
    kp_now = s.get("kp_estimated_now") or s.get("kp_last")
    if kp_now is not None and kp_now >= 4.67 and cooled("last_storm", 6):
        g = s.get("g_scale_now") or 1
        out.append(("storm", f"🌌 <b>Geomagnetic storm in progress</b>: Kp ≈ {kp_label(kp_now)} ({G_TEXT.get(g, 'storm')}). "
                             "Aurora may be visible at high latitudes tonight."))
        sub["last_storm"] = now.isoformat()
    if sub.get("flares"):
        f = data.get("flare", {})
        cls = (f.get("xray_now_class") or "")
        if cls[:1] in ("X",) or (cls[:1] == "M" and float(cls[1:] or 0) >= 5):
            if cooled("last_flare", 3):
                out.append(("flare", f"💥 <b>Strong solar flare</b> in progress: {cls}. HF radio blackouts likely on the sunlit side."))
                sub["last_flare"] = now.isoformat()
    return out


def run(state_path: Path, site_url: str, token: str, dry_run: bool = False) -> dict:
    tg = Telegram(token)
    state = load_state(state_path, token)
    data = fetch_latest(site_url)
    now = pd.Timestamp.now("UTC")
    stats = {"commands": 0, "alerts": 0, "removed": 0}
    for upd in tg.updates(state.get("offset", 0)):
        state["offset"] = upd["update_id"] + 1
        msg = upd.get("message") or upd.get("edited_message")
        if not msg or "text" not in msg:
            continue
        chat_id = str(msg["chat"]["id"])
        reply = handle_command(state, chat_id, msg["text"], data)
        if reply and not dry_run:
            tg.send(chat_id, reply)
        stats["commands"] += 1
    if data.get("storm", {}).get("status") in ("ok", "degraded"):
        for chat_id, sub in list(state["subscribers"].items()):
            for _kind, text in alerts_for(sub, data, now):
                if dry_run:
                    continue
                if not tg.send(chat_id, text + f"\n\n{settings.site_url}"):
                    state["subscribers"].pop(chat_id, None)
                    stats["removed"] += 1
                    break
                stats["alerts"] += 1
    state["subscriber_count"] = len(state["subscribers"])
    save_state(state_path, token, state)
    stats["subscribers"] = len(state["subscribers"])
    print(json.dumps(stats))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="botstate/state.enc")
    ap.add_argument("--site-url", default=settings.site_url)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("TELEGRAM_BOT_TOKEN not set; bot is idle.")
        sys.exit(0)
    run(Path(a.state), a.site_url.rstrip("/"), token, a.dry_run)


if __name__ == "__main__":
    main()
