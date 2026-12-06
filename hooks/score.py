"""Native Elodin v0.22.0 Monte Carlo post_run score hook for MARGIN v2.

Validates the completed application evidence under `<run_dir>/margin/` on disk
(including SHA-256 digests and physical/lineage invariants) and returns ONLY
explicit booleans and scalars. Never writes `metrics.json` directly.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

# Ensure repository root is importable when run_hook.py loads this module from hooks/.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from margin.analysis import validate_and_score_run_dir


def post_run(ctx: Any) -> dict[str, Any]:
    """Score one completed native Monte Carlo run directory into explicit scalars."""
    try:
        run_dir = Path(ctx.run_dir)
        summary = validate_and_score_run_dir(run_dir, check_hashes=True)
    except Exception:
        return {"valid": False, "pass": False}

    if not (
        summary.get("complete") is True
        and summary.get("valid") is True
        and isinstance(summary.get("metrics"), dict)
        and isinstance(summary.get("requirements"), dict)
    ):
        return {"valid": False, "pass": False}

    reqs = summary["requirements"]
    metrics = summary["metrics"]
    scalars = {
        "valid": True,
        "pass": bool(summary["pass"]),
        "clearance_m": float(metrics["clearance_m"]),
        "altitude_margin_m": float(reqs["altitude"]["value"]),
        "tilt_margin_rad": float(reqs["tilt"]["value"]),
        "recovery_position_margin_m": float(reqs["recovery_position"]["value"]),
        "recovery_speed_margin_mps": float(reqs["recovery_speed"]["value"]),
        "max_guidance_age_us": int(metrics["max_guidance_age_us"]),
    }

    for key in (
        "clearance_m",
        "altitude_margin_m",
        "tilt_margin_rad",
        "recovery_position_margin_m",
        "recovery_speed_margin_mps",
    ):
        if not math.isfinite(scalars[key]):
            return {"valid": False, "pass": False}

    return scalars
