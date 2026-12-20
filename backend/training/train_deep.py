"""Train the LSTM / Transformer storm models, compare with the GBT baseline, export ONNX.

  python training/train_deep.py --data data/processed --arch lstm transformer --epochs 25 \
         --gbt-eval models/storm/<gbt-version>-eval/storm.joblib --register

Runs anywhere: on a GPU via Modal (training/modal_app.py) or on CPU (GitHub Actions).
Same time-based splits as the GBT: train <=2014, validate 2015-2018, test 2019+.
Rare events: positive-class weighting in the loss + isotonic calibration afterwards.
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
from solarstorm.config import HORIZONS_H  # noqa: E402
from solarstorm.features.geomag import SW_COLS, kp_features, solar_wind_features  # noqa: E402
from solarstorm.models import splits  # noqa: E402
from solarstorm.models.bundle import StormBundle, champion_score, load_bundle, read_registry, register, save_bundle  # noqa: E402
from solarstorm.models.datasets import load_processed, storm_matrix  # noqa: E402
from solarstorm.models.deep import (  # noqa: E402
    STATIC_COLS,
    DeepStormONNX,
    Normalizer,
    build_torch_model,
    export_onnx,
    sequence_frame,
)
from solarstorm.models.evaluate import binary_report, brier  # noqa: E402
from solarstorm.models.gbt import Calibrator  # noqa: E402


def prepare(data):
    X, Y = storm_matrix(data)
    om = data["omni"]
    swf = solar_wind_features(om[SW_COLS])
    kpk = kp_features(data["kp3h"]["kp"], swf.index + pd.Timedelta(hours=1))["kp_last"]
    kpk.index = swf.index
    sf = sequence_frame(swf, kpk)
    pos = sf.index.get_indexer(X.index - pd.Timedelta(hours=1))
    return X, Y, sf, pos


def train_one(arch, seq_arr, static, ycls, ykp, idx_tr, idx_va, pos, epochs, device, fixed_epochs=None, seed=7):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    nh = ycls.shape[1]
    model = build_torch_model(arch, seq_arr.shape[1], static.shape[1], nh).to(device)
    pos_rate = np.nanmean(ycls[idx_tr], axis=0)
    pw = torch.tensor(np.sqrt((1 - pos_rate) / np.maximum(pos_rate, 1e-4)), dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
    huber = nn.HuberLoss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n_ep = fixed_epochs or epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=n_ep * (len(idx_tr) // 512 + 1))
    S = torch.tensor(seq_arr, dtype=torch.float32, device=device)
    ST = torch.tensor(static, dtype=torch.float32, device=device)
    YC = torch.tensor(np.nan_to_num(ycls, nan=0.0), dtype=torch.float32, device=device)
    MC = torch.tensor(~np.isnan(ycls), dtype=torch.float32, device=device)
    YK = torch.tensor(np.nan_to_num(ykp, nan=0.0), dtype=torch.float32, device=device)
    MK = torch.tensor(~np.isnan(ykp), dtype=torch.float32, device=device)
    P = torch.tensor(pos, dtype=torch.long, device=device)
    offs = torch.arange(-seq_arr_len() + 1, 1, device=device)

    def batch(ix):
        w = (P[ix][:, None] + offs[None, :]).clamp(min=0)
        return S[w], ST[ix]

    def predict(ix_all):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(ix_all), 4096):
                ix = torch.tensor(ix_all[i:i + 4096], device=device)
                xb, sb = batch(ix)
                lo, _ = model(xb, sb)
                out.append(torch.sigmoid(lo).cpu().numpy())
        return np.concatenate(out)

    best, best_state, best_ep, history = -1e9, None, 0, []
    for ep in range(n_ep):
        model.train()
        perm = np.random.permutation(idx_tr)
        t0, tot = time.time(), 0.0
        for i in range(0, len(perm), 512):
            ix = torch.tensor(perm[i:i + 512], device=device)
            xb, sb = batch(ix)
            lo, kp = model(xb, sb)
            loss = (bce(lo, YC[ix]) * MC[ix]).sum() / MC[ix].sum().clamp(min=1) + \
                0.1 * (huber(kp, YK[ix]) * MK[ix]).sum() / MK[ix].sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(ix)
        if fixed_epochs:
            history.append({"epoch": ep + 1, "loss": tot / len(perm)})
            continue
        pv = predict(idx_va)
        score = np.mean([binary_report(ycls[idx_va, j][~np.isnan(ycls[idx_va, j])].astype(int),
                                       pv[~np.isnan(ycls[idx_va, j]), j])["pr_auc"] for j in range(nh)])
        history.append({"epoch": ep + 1, "loss": tot / len(perm), "valid_pr_auc": float(score),
                        "sec": round(time.time() - t0, 1)})
        print(f"    {arch} epoch {ep + 1}: loss={tot / len(perm):.4f} valid PR-AUC={score:.4f} "
              f"({time.time() - t0:.0f}s)")
        if score > best:
            best, best_ep = score, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep + 1 - best_ep >= 5:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, predict, best_ep, history


def seq_arr_len():
    from solarstorm.models.deep import SEQ_LEN
    return SEQ_LEN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="models")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--arch", nargs="+", default=["lstm", "transformer"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--gbt-eval", default=None, help="evaluation-stage GBT bundle, for the comparison/ensemble")
    ap.add_argument("--gbt-prod", default=None, help="production GBT bundle to attach the deep model to")
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    version = "deep-" + pd.Timestamp.now('UTC').strftime("%Y%m%d-%H%M")
    data = load_processed(a.data)
    X, Y, sf, pos = prepare(data)
    tr, va, te = splits.holdout_masks(X.index)
    ycols = [f"y_storm_{h}h" for h in HORIZONS_H]
    ycls = Y[ycols].to_numpy(dtype=float)
    ykp = Y[[f"kp_end_{h}h" for h in HORIZONS_H]].to_numpy(dtype=float)
    valid_pos = pos >= 0
    idx = np.arange(len(X))
    idx_tr = idx[tr & valid_pos & ~np.isnan(ycls[:, -1])]
    idx_va = idx[va & valid_pos & ~np.isnan(ycls[:, -1])]
    idx_te = idx[te & valid_pos & ~np.isnan(ycls[:, -1])]
    seq_raw = sf.to_numpy(dtype=float)
    st_raw = X[STATIC_COLS].to_numpy(dtype=float)
    norm = Normalizer.fit(seq_raw[pos[idx_tr]], st_raw[idx_tr])
    seq_n, st_n = norm.seq(seq_raw), norm.static(st_raw)

    gbt_eval = load_bundle(Path(a.gbt_eval)) if a.gbt_eval else None
    g_va = gbt_eval.predict(X.iloc[idx_va]) if gbt_eval else None
    g_te = gbt_eval.predict(X.iloc[idx_te]) if gbt_eval else None

    report = {"version": version, "device": device, "archs": {}}
    best_arch, best_valid = None, -1e9
    trained = {}
    for arch in a.arch:
        t0 = time.time()
        print(f"== {arch}")
        model, predict, best_ep, hist = train_one(arch, seq_n, st_n, ycls, ykp, idx_tr, idx_va, pos, a.epochs, device)
        pv, pt = predict(idx_va), predict(idx_te)
        cals, rep = {}, {"best_epoch": best_ep, "history": hist, "horizons": {}}
        for j, h in enumerate(HORIZONS_H):
            mv, mt = ~np.isnan(ycls[idx_va, j]), ~np.isnan(ycls[idx_te, j])
            cals[h] = Calibrator().fit(pv[mv, j], ycls[idx_va, j][mv].astype(int))
            pv[:, j], pt[:, j] = cals[h].transform(pv[:, j]), cals[h].transform(pt[:, j])
            r = binary_report(ycls[idx_te, j][mt].astype(int), pt[mt, j])
            r["valid_bss"] = binary_report(ycls[idx_va, j][mv].astype(int), pv[mv, j])["bss_climatology"]
            if gbt_eval is not None:  # choose ensemble weight on validation only
                gv, gt = g_va[f"p_storm_{h}h"].to_numpy(), g_te[f"p_storm_{h}h"].to_numpy()
                ws = [0, 0.25, 0.5, 0.75, 1.0]
                bs = [brier(ycls[idx_va, j][mv], (1 - w) * gv[mv] + w * pv[mv, j]) for w in ws]
                w = ws[int(np.argmin(bs))]
                r["gbt_test"] = binary_report(ycls[idx_te, j][mt].astype(int), gt[mt])
                r["ensemble_weight"] = w
                r["ensemble_test"] = binary_report(ycls[idx_te, j][mt].astype(int), (1 - w) * gt[mt] + w * pt[mt, j])
            rep["horizons"][str(h)] = r
            print(f"  {arch} {h:>2}h test BSS={r['bss_climatology']:.3f} ROC={r['roc_auc']:.3f} PR={r['pr_auc']:.3f}"
                  + (f" | GBT BSS={r['gbt_test']['bss_climatology']:.3f} | ens(w={r['ensemble_weight']}) "
                     f"BSS={r['ensemble_test']['bss_climatology']:.3f}" if gbt_eval else ""))
        rep["valid_bss_mean"] = float(np.mean([rep["horizons"][str(h)]["valid_bss"] for h in HORIZONS_H]))
        rep["seconds"] = round(time.time() - t0, 1)
        report["archs"][arch] = rep
        trained[arch] = (model, best_ep, cals)
        if rep["valid_bss_mean"] > best_valid:
            best_arch, best_valid = arch, rep["valid_bss_mean"]
    report["best_arch"] = best_arch

    # production refit of the best architecture (up to one year ago), calibrated on the last year
    last = Y["y_storm_24h"].dropna().index.max()
    cal_start = last - pd.Timedelta(days=365)
    p_tr = idx[(X.index < cal_start - splits.EMBARGO) & valid_pos & ~np.isnan(ycls[:, -1])]
    p_va = idx[(X.index >= cal_start) & valid_pos & ~np.isnan(ycls[:, -1])]
    model, best_ep, _ = trained[best_arch]
    print(f"== production refit: {best_arch}, {best_ep} epochs")
    pmodel, ppredict, _, _ = train_one(best_arch, seq_n, st_n, ycls, ykp, p_tr, p_va, pos, a.epochs, device,
                                       fixed_epochs=max(best_ep, 3))
    pp = ppredict(p_va)
    pcals = {h: Calibrator().fit(pp[~np.isnan(ycls[p_va, j]), j], ycls[p_va, j][~np.isnan(ycls[p_va, j])].astype(int))
             for j, h in enumerate(HORIZONS_H)}
    onnx = export_onnx(pmodel.cpu(), seq_n.shape[1], st_n.shape[1])
    deep = DeepStormONNX(arch=best_arch, horizons=list(HORIZONS_H), onnx_bytes=onnx, norm=norm, calibrators=pcals,
                         static_cols=list(STATIC_COLS))
    out = Path(a.out) / "deep" / version
    out.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(deep, out / "deep.joblib", compress=3)
    (out / "model.onnx").write_bytes(onnx)
    Path(a.reports).mkdir(parents=True, exist_ok=True)
    rep_json = json.dumps(report, indent=2, default=float)
    (Path(a.reports) / f"deep_{version}.json").write_text(rep_json)
    (Path(a.reports) / "deep_latest.json").write_text(rep_json)
    print(f"saved {out}")

    # attach to the production GBT if the validation-chosen ensemble weight is > 0
    if a.gbt_prod and gbt_eval is not None:
        w24 = report["archs"][best_arch]["horizons"]["24"].get("ensemble_weight", 0)
        weights = [report["archs"][best_arch]["horizons"][str(h)].get("ensemble_weight", 0) for h in HORIZONS_H]
        w = float(np.mean(weights))
        base = load_bundle(Path(a.gbt_prod))
        if w > 0:
            ens_version = f"ens-{base.version.replace('gbt-', '')}-{best_arch}"
            ens = StormBundle(version=ens_version, features=base.features, classifiers=base.classifiers,
                              quantiles=base.quantiles, deep=deep, deep_weight=w,
                              meta={**base.meta, "kind": "ensemble", "deep_arch": best_arch, "deep_weight": w,
                                    "deep_version": version})
            ens_test_mean = np.mean([report["archs"][best_arch]["horizons"][str(h)]["ensemble_test"]["bss_climatology"]
                                 for h in HORIZONS_H])
            hz = report["archs"][best_arch]["horizons"]
            ens.meta["headline"] = {**{f"bss_{h}h": float(hz[str(h)]["ensemble_test"]["bss_climatology"]) for h in HORIZONS_H},
                                    **{f"roc_{h}h": float(hz[str(h)]["ensemble_test"]["roc_auc"]) for h in HORIZONS_H},
                                    "valid_bss_24h": base.meta.get("headline", {}).get("valid_bss_24h"),
                                    "ensemble_test_bss_mean": float(ens_test_mean)}
            save_bundle(ens, Path(a.out) / "storm" / ens_version)
            print(f"ensemble bundle {ens_version} (deep weight {w:.2f}, 24h weight {w24})")
            if a.register:
                reg = read_registry()
                champ = champion_score(reg, "storm", "valid_bss_24h")
                register("storm", ens_version, ens.meta["headline"], promote=True)
                print(f"registered + promoted {ens_version} (champion valid_bss_24h={champ})")
        else:
            print("validation prefers the GBT alone (ensemble weight 0) -> production stays GBT")


if __name__ == "__main__":
    main()
