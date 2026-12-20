"""Upload every registered model version that has no GitHub Release yet (gh CLI)."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
reg = json.loads((ROOT / "models" / "registry.json").read_text())
existing = set(subprocess.run(["gh", "release", "list", "--limit", "200", "--json", "tagName", "-q", ".[].tagName"],
                              capture_output=True, text=True).stdout.split())
for family in ("storm", "flare"):
    for v in reg.get(family, {}).get("versions", []):
        tag = v["release_tag"]
        d = ROOT / "models" / family / v["version"]
        if tag in existing or not (d / f"{family}.joblib").exists():
            continue
        notes = f"{family} model {v['version']}\n\nHeadline metrics (test period):\n```\n{json.dumps(v['metrics'], indent=1)}\n```"
        files = [str(p) for p in d.iterdir() if p.is_file()]
        r = subprocess.run(["gh", "release", "create", tag, *files, "--title", tag, "--notes", notes, "--latest=false"],
                           capture_output=True, text=True)
        print(tag, "created" if r.returncode == 0 else "FAILED " + r.stderr)
