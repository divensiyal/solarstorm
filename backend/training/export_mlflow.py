"""Export a compact summary of every MLflow run (for the dashboard's Experiments page)."""

import argparse
import json
import os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="reports/experiments.json")
a = ap.parse_args()
runs = []
try:
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db"))
    for exp in mlflow.search_experiments():
        df = mlflow.search_runs([exp.experiment_id], max_results=200)
        for _, r in df.iterrows():
            runs.append({"experiment": exp.name, "run_id": r["run_id"], "name": r.get("tags.mlflow.runName"),
                         "start": str(r["start_time"]), "status": r["status"],
                         "metrics": {k[8:]: (None if v != v else round(float(v), 4))
                                     for k, v in r.items() if k.startswith("metrics.")},
                         "params": {k[7:]: v for k, v in r.items() if k.startswith("params.") and v == v}})
except Exception as exc:  # noqa: BLE001
    print("mlflow export skipped:", exc)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({"runs": runs}, indent=1, default=str))
print(f"exported {len(runs)} runs -> {a.out}")
