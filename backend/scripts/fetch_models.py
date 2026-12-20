"""Download the production model bundles named in models/registry.json from GitHub Releases."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
reg_path = ROOT / "models" / "registry.json"
if not reg_path.exists():
    print("no registry yet; pipeline will run without models")
    sys.exit(0)
reg = json.loads(reg_path.read_text())
for family in ("storm", "flare"):
    version = reg.get(family, {}).get("production")
    if not version:
        continue
    dest = ROOT / "models" / family / version
    if (dest / f"{family}.joblib").exists():
        continue
    dest.mkdir(parents=True, exist_ok=True)
    tag = f"model-{family}-{version}"
    r = subprocess.run(["gh", "release", "download", tag, "-D", str(dest), "--clobber"], capture_output=True, text=True)
    print(f"{family}: {tag} -> {'ok' if r.returncode == 0 else 'FAILED ' + r.stderr.strip()}")
