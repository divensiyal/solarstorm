"""Train, evaluate, benchmark and register the gradient-boosted models.

  python training/train_gbt.py --data data/processed --family all --register

Two stages per model family:
  A. evaluation  — train <=2014, validate 2015-2018 (early stopping, calibration, threshold),
                   test 2019-latest (cycle-25 maximum). These are the reported skill scores.
  B. production  — same recipe refit on everything up to one year ago, calibrated on the
                   most recent year, so the live model knows the current solar cycle.
Everything is logged to MLflow (local SQLite store by default, or MLFLOW_TRACKING_URI).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solarstorm.config import HORIZONS_H, ROOT  # noqa: E402
from solarstorm.models import benchmark, splits  # noqa: E402
from solarstorm.models.bundle import (  # noqa: E402
    QUANTILES,
    FlareBundle,
    StormBundle,
    champion_score,
    read_registry,
    register,
    save_bundle,
)
from solarstorm.models.datasets import flare_matrix, load_processed, storm_matrix  # noqa: E402
from solarstorm.models.evaluate import binary_report, contingency, reliability  # noqa: E402
from solarstorm.models.gbt import fit_binary, fit_quantile  # noqa: E402

try:
    import mlflow
except ImportError:  # training still works without MLflow installed
    mlflow = None


def _mlflow_start(experiment: str, run_name: str):
    if mlflow is None:
        return None
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlruns.db'}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    return mlflow.start_run(run_name=run_name)


def _log_metrics(prefix: str, d: dict):
    if mlflow is None or mlflow.active_run() is None:
        return
    flat = {f"{prefix}.{k}": float(v) for k, v in d.items()
            if isinstance(v, (int, float, np.floating)) and np.isfinite(v)}
    mlflow.log_metrics(flat)


def _clean(d):
    return json.loads(json.dumps(d, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))


# ======================================================================== storms
def train_storm(data: dict, out_dir: Path, version: str, walk_forward: bool = True) -> tuple[StormBundle, dict]:
    t0 = time.time()
    X, Y = storm_matrix(data)
    feats = list(X.columns)
    tr, va, te = splits.holdout_masks(X.index)
    report: dict = {"family": "storm", "version": version, "n_features": len(feats),
                    "periods": {"train": [str(X.index[tr].min()), str(X.index[tr].max())],
                                "valid": [str(X.index[va].min()), str(X.index[va].max())],
                                "test": [str(X.index[te].min()), str(X.index[te].max())]},
                    "horizons": {}}
    clfs, quants, thresholds = {}, {}, {}
    test_pred = pd.DataFrame(index=X.index[te])
    for h in HORIZONS_H:
        y = Y[f"y_storm_{h}h"]
        m_tr, m_va, m_te = tr & y.notna(), va & y.notna(), te & y.notna()
        clf = fit_binary(X[m_tr], y[m_tr].astype(int), X[m_va], y[m_va].astype(int), feats)
        clfs[h], thresholds[h] = clf, clf.threshold
        p_te = clf.predict_proba(X[m_te])
        test_pred.loc[X.index[m_te], f"p_storm_{h}h"] = p_te
        rep = binary_report(y[m_te].astype(int), p_te, threshold=clf.threshold)
        rep["valid"] = binary_report(y[m_va].astype(int), clf.predict_proba(X[m_va]), threshold=clf.threshold)
        rep["climatology_rate_train"] = float(y[m_tr].mean())
        pers = contingency(y[m_te].astype(int), X.loc[m_te, "kp_last"] >= 4.67 - 1e-6)
        rep["persistence"] = {"pod": pers.pod, "far": pers.far, "tss": pers.tss, "hss": pers.hss}
        rep["reliability"] = reliability(y[m_te].astype(int), p_te)
        rep["n_rounds"] = clf.__dict__.get("n_rounds")
        rep["top_features"] = clf.importance().head(15).round(1).to_dict()
        # quantile regression of Kp at t+h (inputs for drag models: median and 10-90% band)
        k = Y[f"kp_end_{h}h"]
        q_tr, q_va, q_te = tr & k.notna(), va & k.notna(), te & k.notna()
        quants[h] = {a: fit_quantile(X[q_tr], k[q_tr], X[q_va], k[q_va], feats, a) for a in QUANTILES}
        q50 = quants[h][0.5].predict(X[q_te])
        test_pred.loc[X.index[q_te], f"kp_q50_{h}h"] = q50
        lo, hi = quants[h][0.1].predict(X[q_te]), quants[h][0.9].predict(X[q_te])
        rep["kp_regression"] = {"mae": float(np.mean(np.abs(q50 - k[q_te]))),
                                "persistence_mae": float(np.nanmean(np.abs(X.loc[q_te, "kp_last"] - k[q_te]))),
                                "coverage_10_90": float(np.mean((k[q_te] >= lo) & (k[q_te] <= hi)))}
        report["horizons"][str(h)] = rep
        _log_metrics(f"test.h{h}", {k2: v for k2, v in rep.items() if not isinstance(v, (dict, list))})
        print(f"  storm {h:>2}h  test BSS={rep['bss_climatology']:.3f} ROC={rep['roc_auc']:.3f} "
              f"PR={rep['pr_auc']:.3f} TSS={rep['tss']:.3f}  (persistence TSS={pers.tss:.3f})  "
              f"Kp MAE={rep['kp_regression']['mae']:.2f}")

    if walk_forward:
        wf = {}
        for h in HORIZONS_H:
            y = Y[f"y_storm_{h}h"]
            scores = []
            for ftr, fva, name in splits.walk_forward(X.index, 2011, 2017)[::3]:
                a, b = ftr & y.notna(), fva & y.notna()
                if y[b].sum() < 5:
                    continue
                m = fit_binary(X[a], y[a].astype(int), X[b], y[b].astype(int), feats, calibrate=False)
                r = binary_report(y[b].astype(int), m.raw(X[b]))
                scores.append({"year": name, "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"]})
            wf[str(h)] = scores
        report["walk_forward"] = wf

    report["benchmark"] = benchmark.storm_benchmark(test_pred, Y, X, data, thresholds, HORIZONS_H)

    # ----------------------------------------------------------- stage B: production refit
    last = Y["y_storm_24h"].dropna().index.max()
    cal_start = last - pd.Timedelta(days=365)
    ptr = X.index < cal_start - splits.EMBARGO
    pva = X.index >= cal_start
    prod_clfs, prod_q = {}, {}
    for h in HORIZONS_H:
        y = Y[f"y_storm_{h}h"]
        a, b = ptr & y.notna(), pva & y.notna()
        rounds = int((clfs[h].__dict__.get("n_rounds") or 500) * 1.15)
        prod_clfs[h] = fit_binary(X[a], y[a].astype(int), X[b], y[b].astype(int), feats, fixed_rounds=rounds)
        k = Y[f"kp_end_{h}h"]
        a2 = ptr & k.notna()
        prod_q[h] = {al: fit_quantile(X[a2], k[a2], None, None, feats, al,
                                      fixed_rounds=int((quants[h][al].__dict__.get("n_rounds") or 300) * 1.15))
                     for al in QUANTILES}
    report["production"] = {"train_end": str(cal_start - splits.EMBARGO), "calibration": [str(cal_start), str(last)]}
    report["seconds"] = round(time.time() - t0, 1)
    bundle = StormBundle(version=version, features=feats, classifiers=prod_clfs, quantiles=prod_q,
                         meta={"family": "storm", "kind": "gbt", "headline": _storm_headline(report)})
    save_bundle(bundle, out_dir / "storm" / version)
    # evaluation-stage bundle too (for reproducibility of the reported numbers)
    save_bundle(StormBundle(version=version + "-eval", features=feats, classifiers=clfs, quantiles=quants,
                            meta={"family": "storm", "kind": "gbt", "stage": "evaluation"}),
                out_dir / "storm" / (version + "-eval"))
    return bundle, report


def _storm_headline(rep: dict) -> dict:
    h = rep["horizons"]
    return {f"bss_{k}h": h[k]["bss_climatology"] for k in h} | {f"tss_{k}h": h[k]["tss"] for k in h} | \
           {f"roc_{k}h": h[k]["roc_auc"] for k in h} | {"valid_bss_24h": h["24"]["valid"]["bss_climatology"]}


# ======================================================================== flares
def train_flare(data: dict, out_dir: Path, version: str) -> tuple[FlareBundle, dict]:
    t0 = time.time()
    X, Y = flare_matrix(data)
    feats = list(X.columns)
    tr, va, te = splits.holdout_masks(X.index)
    report: dict = {"family": "flare", "version": version, "n_features": len(feats), "classes": {},
                    "periods": {"test": [str(X.index[te].min()), str(X.index[te].max())]}}
    clfs = {}
    test_pred = pd.DataFrame(index=X.index[te])
    for cls in ("m", "x"):
        y = Y[f"y_{cls}_24h"]
        a, b, c = tr & y.notna(), va & y.notna(), te & y.notna()
        clf = fit_binary(X[a], y[a].astype(int), X[b], y[b].astype(int), feats)
        clfs[cls] = clf
        p = clf.predict_proba(X[c])
        test_pred.loc[X.index[c], f"p_{cls}_24h"] = p
        rep = binary_report(y[c].astype(int), p, threshold=clf.threshold)
        rep["valid"] = binary_report(y[b].astype(int), clf.predict_proba(X[b]), threshold=clf.threshold)
        rep["reliability"] = reliability(y[c].astype(int), p)
        rep["top_features"] = clf.importance().head(15).round(1).to_dict()
        rep["n_rounds"] = clf.__dict__.get("n_rounds")
        report["classes"][cls] = rep
        _log_metrics(f"test.{cls}", {k: v for k, v in rep.items() if not isinstance(v, (dict, list))})
        print(f"  flare {cls.upper()}  test BSS={rep['bss_climatology']:.3f} ROC={rep['roc_auc']:.3f} "
              f"TSS={rep['tss']:.3f} events={rep['events']}")
    report["benchmark"] = benchmark.flare_benchmark(test_pred, Y, X, data)
    last = Y["y_m_24h"].dropna().index.max()
    cal_start = last - pd.Timedelta(days=365)
    ptr, pva = X.index < cal_start - splits.EMBARGO, X.index >= cal_start
    prod = {}
    for cls in ("m", "x"):
        y = Y[f"y_{cls}_24h"]
        a, b = ptr & y.notna(), pva & y.notna()
        prod[cls] = fit_binary(X[a], y[a].astype(int), X[b], y[b].astype(int), feats,
                               fixed_rounds=int((clfs[cls].__dict__.get("n_rounds") or 400) * 1.15))
    report["seconds"] = round(time.time() - t0, 1)
    head = {"bss_m": report["classes"]["m"]["bss_climatology"], "bss_x": report["classes"]["x"]["bss_climatology"],
            "tss_m": report["classes"]["m"]["tss"], "roc_m": report["classes"]["m"]["roc_auc"],
            "valid_bss_m": report["classes"]["m"]["valid"]["bss_climatology"]}
    bundle = FlareBundle(version=version, features=feats, classifiers=prod,
                         meta={"family": "flare", "kind": "gbt", "headline": head})
    save_bundle(bundle, out_dir / "flare" / version)
    return bundle, report


# ======================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="models")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--family", default="all", choices=["all", "storm", "flare"])
    ap.add_argument("--version", default=None)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--promote", default="auto", choices=["auto", "always", "never"])
    ap.add_argument("--no-walk-forward", action="store_true")
    a = ap.parse_args()
    version = a.version or "gbt-" + pd.Timestamp.now('UTC').strftime("%Y%m%d-%H%M")
    data = load_processed(a.data)
    out, reports = Path(a.out), Path(a.reports)
    reports.mkdir(parents=True, exist_ok=True)
    reg = read_registry()
    for family in (["storm", "flare"] if a.family == "all" else [a.family]):
        print(f"== {family} {version}")
        run = _mlflow_start(f"solarstorm-{family}", version)
        try:
            if family == "storm":
                bundle, rep = train_storm(data, out, version, walk_forward=not a.no_walk_forward)
                key, score = "valid_bss_24h", bundle.meta["headline"]["valid_bss_24h"]
            else:
                bundle, rep = train_flare(data, out, version)
                key, score = "valid_bss_m", bundle.meta["headline"]["valid_bss_m"]
            rep = _clean(rep)
            path = reports / f"{family}_{version}.json"
            path.write_text(json.dumps(rep, indent=2))
            (reports / f"{family}_latest.json").write_text(json.dumps(rep, indent=2))
            if run is not None:
                mlflow.log_params({"version": version, "n_features": rep["n_features"], "family": family})
                mlflow.log_artifact(str(path))
                mlflow.log_artifacts(str(out / family / version), artifact_path="bundle")
            if a.register:
                champ = champion_score(reg, family, key)
                promote = a.promote == "always" or (a.promote == "auto" and (champ is None or score >= champ - 0.005))
                reg = register(family, version, bundle.meta["headline"], promote)
                print(f"  registered {family} {version} (validation {key}={score:.3f}, champion={champ}) "
                      f"-> {'PROMOTED' if promote else 'kept as challenger'}")
        finally:
            if run is not None:
                mlflow.end_run()


if __name__ == "__main__":
    main()
