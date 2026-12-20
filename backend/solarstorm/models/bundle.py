"""Versioned model bundles + a tiny model registry.

A *bundle* is everything needed to turn a feature row into forecasts (all horizons,
calibrators, thresholds, optional deep model). Bundles are saved with joblib, uploaded
as GitHub Release assets (tag `model-<family>-<version>`), and `models/registry.json`
records which version is in production. Promotion is champion/challenger: a newly
trained model only replaces production if it scores at least as well on validation.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import HORIZONS_H, ROOT

REGISTRY_PATH = ROOT / "models" / "registry.json"
QUANTILES = (0.1, 0.5, 0.9)


@dataclass
class StormBundle:
    version: str
    features: list[str]
    classifiers: dict  # horizon -> BinaryGBT
    quantiles: dict  # horizon -> {alpha: QuantileGBT}
    deep: object | None = None  # optional DeepStormONNX for ensembling
    deep_weight: float = 0.0
    meta: dict = field(default_factory=dict)

    def predict(self, feats: pd.DataFrame, context: dict | None = None) -> pd.DataFrame:
        """context={'seq_frame': hourly sequence channels} enables the deep model, if attached."""
        out = pd.DataFrame(index=feats.index)
        deep_p = None
        if self.deep is not None and self.deep_weight > 0 and context is not None:
            deep_p = self.deep.predict(feats, context)
        prev = np.zeros(len(feats))
        for h in sorted(self.classifiers):
            p = self.classifiers[h].predict_proba(feats)
            if deep_p is not None and f"p_storm_{h}h" in deep_p:
                d = deep_p[f"p_storm_{h}h"].to_numpy(dtype=float)
                p = np.where(np.isnan(d), p, (1 - self.deep_weight) * p + self.deep_weight * d)
            p = np.maximum(p, prev)  # P(storm within 24h) can't be below P(within 12h)
            prev = p
            out[f"p_storm_{h}h"] = p
            for a, q in self.quantiles.get(h, {}).items():
                out[f"kp_q{int(a * 100):02d}_{h}h"] = q.predict(feats)
        for h in self.quantiles:  # keep quantiles ordered
            cols = [f"kp_q{int(a * 100):02d}_{h}h" for a in QUANTILES if f"kp_q{int(a * 100):02d}_{h}h" in out]
            if len(cols) == 3:
                out[cols] = np.sort(out[cols].to_numpy(), axis=1)
        for a in QUANTILES:  # max Kp over 24 h can't be below max Kp over 12 h (nested windows)
            prev_q = None
            for h in sorted(self.quantiles):
                col = f"kp_q{int(a * 100):02d}_{h}h"
                if col in out:
                    if prev_q is not None:
                        out[col] = np.maximum(out[col].to_numpy(), prev_q)
                    prev_q = out[col].to_numpy()
        return out


@dataclass
class FlareBundle:
    version: str
    features: list[str]
    classifiers: dict  # 'm' | 'x' -> BinaryGBT
    meta: dict = field(default_factory=dict)

    def predict(self, feats: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=feats.index)
        out["p_m_24h"] = self.classifiers["m"].predict_proba(feats)
        out["p_x_24h"] = np.minimum(self.classifiers["x"].predict_proba(feats), out["p_m_24h"])
        return out


def save_bundle(bundle, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    family = "storm" if isinstance(bundle, StormBundle) else "flare"
    path = directory / f"{family}.joblib"
    joblib.dump(bundle, path, compress=3)
    (directory / "meta.json").write_text(json.dumps({"version": bundle.version, **bundle.meta}, indent=2,
                                                    default=str))
    return path


def load_bundle(path: Path):
    return joblib.load(path)


# ------------------------------------------------------------------ registry
def read_registry(path: Path = REGISTRY_PATH) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"storm": {"production": None, "versions": []}, "flare": {"production": None, "versions": []}}


def register(family: str, version: str, metrics: dict, promote: bool, path: Path = REGISTRY_PATH,
             extra: dict | None = None) -> dict:
    reg = read_registry(path)
    entry = {"version": version, "created": pd.Timestamp.now('UTC').isoformat(),
             "git_sha": os.environ.get("GITHUB_SHA", _git_sha()), "release_tag": f"model-{family}-{version}",
             "metrics": metrics, **(extra or {})}
    reg[family]["versions"] = [v for v in reg[family]["versions"] if v["version"] != version] + [entry]
    if promote:
        reg[family]["production"] = version
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reg, indent=2, default=str))
    return reg


def champion_score(reg: dict, family: str, key: str) -> float | None:
    prod = reg.get(family, {}).get("production")
    for v in reg.get(family, {}).get("versions", []):
        if v["version"] == prod:
            return v["metrics"].get(key)
    return None


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def resolve_model_path(family: str, models_dir: Path) -> Path | None:
    """Find the production bundle locally (pipeline downloads it from the release first)."""
    reg = read_registry()
    version = reg.get(family, {}).get("production")
    candidates = []
    if version:
        candidates.append(models_dir / family / version / f"{family}.joblib")
    candidates += sorted((models_dir / family).glob(f"*/{family}.joblib"), reverse=True) if (models_dir / family).exists() else []
    for c in candidates:
        if c.exists():
            return c
    return None


HORIZONS = HORIZONS_H
