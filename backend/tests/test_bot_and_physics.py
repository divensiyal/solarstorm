import numpy as np
import pandas as pd

from solarstorm import physics
from solarstorm.alerts import telegram_bot as bot
from solarstorm.models.evaluate import binary_report, contingency
from solarstorm.targets import flare_targets, storm_targets


def _data(p24=0.7, kp=2.0):
    return {"storm": {"status": "ok", "issued": "2026-12-20T00:00:00Z", "kp_last": kp, "g_scale_now": 0,
                      "horizons": [{"hours": h, "p_storm": p24 * h / 24, "kp_median": 3.0, "noaa_storm": False}
                                   for h in (3, 6, 12, 24)]},
            "flare": {"p_m": 0.2, "p_x": 0.02, "xray_now_class": "M6.1"}}


def test_bot_subscribe_threshold_and_cooldown():
    state = {"offset": 0, "subscribers": {}}
    assert "Subscribed" in bot.handle_command(state, "1", "/start", _data())
    assert "40%" in bot.handle_command(state, "1", "/threshold 40", _data())
    assert state["subscribers"]["1"]["threshold"] == 0.4
    now = pd.Timestamp("2026-12-20 00:05", tz="UTC")
    sub = state["subscribers"]["1"]
    assert [k for k, _ in bot.alerts_for(sub, _data(0.7), now)] == ["watch"]
    assert bot.alerts_for(sub, _data(0.75), now + pd.Timedelta(hours=1)) == []  # cooldown
    assert [k for k, _ in bot.alerts_for(sub, _data(0.95), now + pd.Timedelta(hours=2))] == ["watch"]  # big jump
    bot.handle_command(state, "1", "/flares on", _data())
    kinds = [k for k, _ in bot.alerts_for(sub, _data(0.1, kp=5.33), now + pd.Timedelta(hours=3))]
    assert kinds == ["storm", "flare"]
    assert "Unsubscribed" in bot.handle_command(state, "1", "/stop", _data())


def test_physics_helpers():
    assert physics.flux_to_class(2.3e-5) == "M2.3" and np.isclose(physics.class_to_flux("X1.5"), 1.5e-4)
    assert physics.kp_to_g_scale(4.67) == 1 and physics.kp_to_g_scale(4.33) == 0 and physics.kp_to_g_scale(9) == 5
    assert physics.r_scale(1.2e-4) == 3 and physics.s_scale(150) == 2
    assert physics.newell_coupling(400, 0, 5) < 1e-9 < physics.newell_coupling(400, 0, -5)  # north vs south
    assert physics.electric_field_mv_m(500, -10) == 5.0
    assert 40 * 60 < physics.propagation_delay_s(400) < 70 * 60
    assert 20 < physics.geomagnetic_latitude(32.78, 78.96) < 30  # Hanle, Ladakh


def test_storm_targets_no_lookback():
    t = pd.date_range("2024-05-10", periods=16, freq="3h", tz="UTC")
    kp = pd.Series([2, 2, 3, 4, 7.67, 9, 8.67, 6, 5, 4, 3, 3, 2, 2, 2, 2], index=t, dtype=float)
    issue = pd.date_range("2024-05-10 01:00", periods=30, freq="1h", tz="UTC")
    Y = storm_targets(kp, issue)
    r = Y.loc[pd.Timestamp("2024-05-10 09:00", tz="UTC")]
    assert r["y_storm_3h"] == 0 and r["y_storm_6h"] == 1 and r["kp_max_6h"] == 7.67
    r = Y.loc[pd.Timestamp("2024-05-10 10:00", tz="UTC")]  # window (10,13] overlaps bins 09 and 12
    assert r["kp_max_3h"] == 7.67 and r["kp_end_3h"] == 7.67


def test_flare_targets_window():
    fl = pd.DataFrame({"peak_time": pd.to_datetime(["2024-05-10 06:54", "2024-05-11 01:23"], utc=True),
                       "flux": [3.9e-4, 5.8e-5]})
    issue = pd.date_range("2024-05-09 00:00", periods=48, freq="1h", tz="UTC")
    Y = flare_targets(fl, issue)
    assert Y.loc["2024-05-09 07:00", "y_x_24h"] == 1 and Y.loc["2024-05-10 07:00", "y_x_24h"] == 0
    assert Y.loc["2024-05-10 07:00", "y_m_24h"] == 1


def test_metrics():
    c = contingency([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
    assert c.hits == 1 and np.isclose(c.tss, 0.5 - 1 / 3)
    r = binary_report([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5)
    assert r["roc_auc"] == 1.0 and r["tss"] == 1.0 and r["bss_climatology"] > 0.8


def test_bundle_keeps_probabilities_and_kp_ranges_consistent_across_horizons():
    import numpy as np
    import pandas as pd

    from solarstorm.models.bundle import StormBundle

    class Const:
        def __init__(self, v):
            self.v = v

        def predict_proba(self, X):
            return np.full(len(X), self.v)

        def predict(self, X):
            return np.full(len(X), self.v)

    probs = {3: 0.2, 6: 0.1, 12: 0.3, 24: 0.25}
    kp = {3: (1.0, 2.0, 3.0), 6: (0.5, 1.5, 4.0), 12: (2.0, 1.0, 2.5), 24: (0.1, 0.2, 0.3)}
    b = StormBundle(version="t", features=["x"], classifiers={h: Const(p) for h, p in probs.items()},
                    quantiles={h: {0.1: Const(a), 0.5: Const(m), 0.9: Const(c)} for h, (a, m, c) in kp.items()})
    out = b.predict(pd.DataFrame({"x": [0.0]})).iloc[0]
    p = [out[f"p_storm_{h}h"] for h in (3, 6, 12, 24)]
    assert p == sorted(p)
    for q in ("10", "50", "90"):
        series = [out[f"kp_q{q}_{h}h"] for h in (3, 6, 12, 24)]
        assert series == sorted(series)
    for h in (3, 6, 12, 24):
        assert out[f"kp_q10_{h}h"] <= out[f"kp_q50_{h}h"] <= out[f"kp_q90_{h}h"]
