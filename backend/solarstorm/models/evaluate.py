"""Verification metrics used in space-weather forecasting.

Big storms and X-class flares are rare, so plain accuracy is meaningless (always
saying "no storm" is ~95% accurate). We report:
  * Brier score + Brier skill score (BSS) vs climatology — probability quality
  * ROC-AUC and PR-AUC — ranking quality; PR-AUC is honest under heavy imbalance
  * TSS (true skill statistic) and HSS (Heidke skill score) — yes/no skill at a threshold;
    TSS is insensitive to the event rate, which is why flare papers prefer it
  * reliability curve — does "30%" really happen 30% of the time?
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class Contingency:
    hits: int
    misses: int
    false_alarms: int
    correct_negatives: int

    @property
    def pod(self) -> float:  # probability of detection (recall)
        d = self.hits + self.misses
        return self.hits / d if d else float("nan")

    @property
    def far(self) -> float:  # false alarm ratio
        d = self.hits + self.false_alarms
        return self.false_alarms / d if d else float("nan")

    @property
    def pofd(self) -> float:  # probability of false detection
        d = self.false_alarms + self.correct_negatives
        return self.false_alarms / d if d else float("nan")

    @property
    def tss(self) -> float:
        return self.pod - self.pofd

    @property
    def hss(self) -> float:
        a, b, c, d = self.hits, self.false_alarms, self.misses, self.correct_negatives
        den = (a + c) * (c + d) + (a + b) * (b + d)
        return 2 * (a * d - b * c) / den if den else float("nan")


def contingency(y_true, y_pred_bool) -> Contingency:
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred_bool).astype(bool)
    return Contingency(int((y & p).sum()), int((y & ~p).sum()), int((~y & p).sum()), int((~y & ~p).sum()))


def brier(y_true, prob) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    return float(np.mean((p - y) ** 2))


def brier_skill(y_true, prob, reference=None) -> float:
    """BSS = 1 - BS/BS_ref. Reference defaults to the event rate (climatology)."""
    y = np.asarray(y_true, dtype=float)
    ref = np.full_like(y, y.mean()) if reference is None else np.asarray(reference, dtype=float)
    bs_ref = brier(y, ref)
    return float(1 - brier(y, prob) / bs_ref) if bs_ref > 0 else float("nan")


def best_tss_threshold(y_true, prob, grid=None) -> tuple[float, float]:
    """Threshold that maximises TSS (chosen on validation data, never on test)."""
    grid = np.linspace(0.02, 0.9, 89) if grid is None else grid
    best = (0.5, -1.0)
    for t in grid:
        s = contingency(y_true, np.asarray(prob) >= t).tss
        if np.isfinite(s) and s > best[1]:
            best = (float(t), float(s))
    return best


def reliability(y_true, prob, bins: int = 10) -> list[dict]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=False):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            out.append({"bin_low": float(lo), "bin_high": float(hi), "n": int(m.sum()),
                        "mean_forecast": float(p[m].mean()), "observed_rate": float(y[m].mean())})
    return out


def binary_report(y_true, prob, threshold: float | None = None) -> dict:
    """All headline metrics for one probabilistic yes/no forecast."""
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(prob, dtype=float), 0, 1)
    rep: dict = {"n": int(len(y)), "events": int(y.sum()), "event_rate": float(y.mean()) if len(y) else float("nan"),
                 "brier": brier(y, p), "bss_climatology": brier_skill(y, p)}
    both = len(np.unique(y)) == 2
    rep["roc_auc"] = float(roc_auc_score(y, p)) if both else float("nan")
    rep["pr_auc"] = float(average_precision_score(y, p)) if both else float("nan")
    if threshold is not None:
        c = contingency(y, p >= threshold)
        rep.update({"threshold": float(threshold), **asdict(c), "pod": c.pod, "far": c.far,
                    "tss": c.tss, "hss": c.hss})
    return rep
