"""Sequence models (LSTM and Transformer) for storm forecasting.

Instead of hand-made rolling statistics, these read the raw last 48 hours of solar wind
as a sequence and learn the patterns themselves (e.g. "Bz turned south 4 hours ago and
has stayed there while speed jumped" = CME sheath arriving).

Training uses PyTorch (GPU on Modal, or CPU). For serving we export to ONNX and run it
with onnxruntime, so the hourly pipeline doesn't need to install PyTorch (~800 MB).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEQ_LEN = 48
SEQ_COLS = ["bz", "by", "bt", "v", "n", "temp_log", "pdyn", "ey", "newell", "clock_sin", "clock_cos",
            "missing_6h", "kp_known"]
LEGACY_STATIC_COLS = ["kp_last", "kp_prev", "kp_max_24h", "kp_mean_24h", "hours_since_storm", "f107_prev",
                      "f107_81d", "ssn_prev", "doy_sin", "doy_cos", "ut_sin", "ut_cos"]
STATIC_COLS = ["kp_last", "kp_prev", "kp_max_24h", "kp_mean_24h", "hours_since_storm", "f107_prev",
               "f107_81d", "ssn_prev", "doy_sin", "doy_cos", "ut_sin", "ut_cos",
               "kp_rec_max_24h", "kp_rec_mean_24h", "v_rec_max_24h"]


def sequence_frame(swf: pd.DataFrame, kp_known: pd.Series) -> pd.DataFrame:
    """Per-hour channels, labelled by hour. kp_known[H] = latest completed Kp as of H+1h."""
    f = swf.copy()
    f["kp_known"] = kp_known.reindex(f.index).to_numpy()
    return f[SEQ_COLS]


@dataclass
class Normalizer:
    seq_mean: list
    seq_std: list
    st_mean: list
    st_std: list

    @classmethod
    def fit(cls, seq: np.ndarray, static: np.ndarray):
        return cls(np.nanmean(seq, 0).tolist(), (np.nanstd(seq, 0) + 1e-6).tolist(),
                   np.nanmean(static, 0).tolist(), (np.nanstd(static, 0) + 1e-6).tolist())

    def seq(self, x):
        return np.nan_to_num((x - np.asarray(self.seq_mean)) / np.asarray(self.seq_std), nan=0.0).astype(np.float32)

    def static(self, x):
        return np.nan_to_num((x - np.asarray(self.st_mean)) / np.asarray(self.st_std), nan=0.0).astype(np.float32)


def windows(seq_arr: np.ndarray, end_pos: np.ndarray, L: int = SEQ_LEN) -> np.ndarray:
    """seq_arr [T, C]; end_pos = position of the hour labelled t-1 for each issue time t."""
    offs = np.arange(-L + 1, 1)
    idx = np.clip(end_pos[:, None] + offs[None, :], 0, len(seq_arr) - 1)
    out = seq_arr[idx]
    out[(end_pos[:, None] + offs[None, :]) < 0] = 0.0
    return out


def build_torch_model(arch: str, n_seq: int, n_static: int, n_h: int):
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.static = nn.Sequential(nn.Linear(n_static, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
            self.trunk = nn.Sequential(nn.Linear(d + 64, 128), nn.GELU(), nn.Dropout(0.1))
            self.cls = nn.Linear(128, n_h)
            self.reg = nn.Linear(128, n_h)

        def forward(self, z, s):
            h = self.trunk(torch.cat([z, self.static(s)], dim=1))
            return self.cls(h), self.reg(h)

    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(n_seq, 64)
            self.rnn = nn.LSTM(64, 96, num_layers=2, batch_first=True, dropout=0.1)
            self.head = Head(96)

        def forward(self, x, s):
            y, _ = self.rnn(torch.relu(self.inp(x)))
            return self.head(y[:, -1, :], s)

    class TransformerNet(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.inp = nn.Linear(n_seq, d)
            self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN, d))
            layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            self.head = Head(2 * d)

        def forward(self, x, s):
            y = self.enc(self.inp(x) + self.pos[:, -x.shape[1]:, :])
            return self.head(torch.cat([y[:, -1, :], y.mean(1)], dim=1), s)

    return LSTMNet() if arch == "lstm" else TransformerNet()


@dataclass
class DeepStormONNX:
    """Serving wrapper: ONNX graph + normalisation + per-horizon calibrators."""
    arch: str
    horizons: list
    onnx_bytes: bytes
    norm: Normalizer
    calibrators: dict = field(default_factory=dict)
    static_cols: list = field(default_factory=lambda: list(LEGACY_STATIC_COLS))  # inputs it was trained on
    _sess: object = field(default=None, repr=False)

    def _session(self):
        if self._sess is None:
            import onnxruntime as ort
            self._sess = ort.InferenceSession(self.onnx_bytes, providers=["CPUExecutionProvider"])
        return self._sess

    def predict_arrays(self, seq: np.ndarray, static: np.ndarray) -> np.ndarray:
        logits, _kp = self._session().run(None, {"seq": self.norm.seq(seq), "static": self.norm.static(static)})
        p = 1 / (1 + np.exp(-logits))
        for i, h in enumerate(self.horizons):
            if h in self.calibrators:
                p[:, i] = self.calibrators[h].transform(p[:, i])
        return p

    def predict(self, feats: pd.DataFrame, context: dict | None = None) -> pd.DataFrame:
        if context is None or "seq_frame" not in context:
            return pd.DataFrame(index=feats.index)
        sf = context["seq_frame"]
        pos = sf.index.get_indexer(feats.index - pd.Timedelta(hours=1))
        ok = pos >= 0
        out = pd.DataFrame(index=feats.index)
        if ok.any():
            seq = windows(sf.to_numpy(dtype=float), pos[ok])
            cols = getattr(self, "static_cols", LEGACY_STATIC_COLS)
            p = self.predict_arrays(seq, feats.loc[ok, cols].to_numpy(dtype=float))
            for i, h in enumerate(self.horizons):
                out.loc[feats.index[ok], f"p_storm_{h}h"] = p[:, i]
        return out

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_sess"] = None
        return d


def export_onnx(model, n_seq: int, n_static: int) -> bytes:
    import torch
    model.eval()
    if hasattr(torch.backends, "mha"):  # the fused attention fast path isn't exportable
        torch.backends.mha.set_fastpath_enabled(False)
    buf = io.BytesIO()
    torch.onnx.export(model, (torch.zeros(1, SEQ_LEN, n_seq), torch.zeros(1, n_static)), buf,
                      input_names=["seq", "static"], output_names=["logits", "kp"],
                      dynamic_axes={"seq": {0: "b"}, "static": {0: "b"}, "logits": {0: "b"}, "kp": {0: "b"}},
                      opset_version=17, dynamo=False)
    return buf.getvalue()
