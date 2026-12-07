"""Export pre-computed DriftShield predictions & blackout sims for static GitHub Pages hosting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.main import _build_drift_response, _ensure_artifacts
from models.blackout_sim import simulate_blackout


def main() -> None:
    cat, _, summary = _ensure_artifacts()
    sats = cat["satellites"]
    out = {
        "satellites": sats,
        "evaluation_summary": summary,
        "predictions": {str(s["norad_id"]): _build_drift_response(s["norad_id"], 24.0) for s in sats},
        "blackouts": {
            f"{s['norad_id']}_{d}": simulate_blackout(s, duration_minutes=d)
            for s in sats
            for d in [15, 60, 180, 360]
        },
    }
    dest = ROOT_DIR / "frontend" / "public" / "demo-snapshot.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out), encoding="utf-8")
    print(f"Wrote {dest} ({dest.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
