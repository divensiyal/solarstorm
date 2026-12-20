"""GPU training on Modal (https://modal.com).

  modal run training/modal_app.py --arch "lstm transformer" --epochs 30

What happens:
  1. The processed Parquet dataset is uploaded to a persistent Modal Volume (once).
  2. A container with PyTorch starts on an NVIDIA T4 GPU and runs training/train_deep.py.
  3. The trained ONNX model, calibrators and the evaluation report come back to your
     machine (or the GitHub Actions runner) under models/deep/ and reports/.
Costs: a full run is ~10-15 GPU-minutes on a T4, well inside Modal's free monthly credit.
Auth: MODAL_TOKEN_ID / MODAL_TOKEN_SECRET env vars (GitHub secrets in CI).
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("solarstorm-train")
volume = modal.Volume.from_name("solarstorm-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy", "pandas", "pyarrow", "scikit-learn", "lightgbm", "joblib",
                 "pydantic-settings", "httpx", "onnx", "onnxruntime", "mlflow-skinny")
    .add_local_dir(ROOT / "solarstorm", "/root/app/solarstorm")
    .add_local_dir(ROOT / "training", "/root/app/training")
)


def _tar_dir(path: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        if path.exists():
            tf.add(path, arcname=".")
    return buf.getvalue()


def _untar(blob: bytes, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        tf.extractall(dest, filter="data")


@app.function(image=image, gpu="T4", volumes={"/data": volume}, timeout=3 * 3600)
def train_remote(dataset_tar: bytes | None, gbt_tar: bytes, archs: list[str], epochs: int) -> bytes:
    import os
    import subprocess
    work = Path("/root/app")
    data_dir = Path("/data/processed")
    if dataset_tar:  # refresh the cached dataset on the volume
        _untar(dataset_tar, data_dir)
        volume.commit()
    _untar(gbt_tar, work / "models_in")
    cmd = ["python", "training/train_deep.py", "--data", str(data_dir), "--out", "models", "--reports", "reports",
           "--epochs", str(epochs), "--arch", *archs]
    evals = sorted((work / "models_in").glob("storm/*-eval/storm.joblib"))
    prods = sorted(p for p in (work / "models_in").glob("storm/gbt-*/storm.joblib") if "-eval" not in str(p))
    if evals and prods:
        cmd += ["--gbt-eval", str(evals[-1]), "--gbt-prod", str(prods[-1])]
    subprocess.run(cmd, cwd=work, check=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for sub in ("models", "reports"):
            if (work / sub).exists():
                tf.add(work / sub, arcname=sub)
    return buf.getvalue()


@app.local_entrypoint()
def main(data: str = "data/processed", models: str = "models", arch: str = "lstm transformer",
         epochs: int = 30, upload: bool = True):
    dataset_tar = _tar_dir(Path(data)) if upload else None
    gbt_tar = _tar_dir(Path(models))
    print(f"uploading dataset ({len(dataset_tar or b'') / 1e6:.1f} MB) and launching a T4 GPU ...")
    result = train_remote.remote(dataset_tar, gbt_tar, arch.split(), epochs)
    _untar(result, ROOT)
    print("artifacts written to models/ and reports/")
