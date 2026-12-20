"""After a Modal GPU run: register the returned ensemble bundle (if validation chose one)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solarstorm.models.bundle import load_bundle, register  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ens = sorted((ROOT / "models" / "storm").glob("ens-*/storm.joblib"), key=lambda p: p.stat().st_mtime)
if not ens:
    print("no ensemble bundle returned (validation preferred the GBT alone)")
    sys.exit(0)
b = load_bundle(ens[-1])
register("storm", b.version, b.meta.get("headline", {}), promote=True)
print("registered + promoted", b.version, "deep weight", b.deep_weight)
