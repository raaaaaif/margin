"""Thin native Elodin v0.22.0 Monte Carlo campaign entrypoint for MARGIN v2.

Contains no duplicate simulation, timing, or scoring logic: delegates directly
to `margin.model.build_hover_world` (planning) and `margin.run.evaluate_case`
(execution).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# Ensure repository root is importable when launched from arbitrary working directories.
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import elodin as el

from margin.analysis import load_strict_json
from margin.model import HORIZON_US, build_hover_world, validate_case_dict
from margin.run import evaluate_case
from margin.runtime import ensure_cranelift_backend


def is_planning_mode() -> bool:
    """Detect native Monte Carlo planning/introspection mode before reading row metadata."""
    if os.environ.get("ELODIN_MONTE_CARLO_PLANNING") == "1":
        return True
    return len(sys.argv) >= 2 and sys.argv[1] in ("plan", "params", "components")


def _resolve_run_dir() -> Path:
    mc_run_dir = os.environ.get("ELODIN_MONTE_CARLO_RUN_DIR", "").strip()
    if mc_run_dir:
        return Path(mc_run_dir).resolve()
    db_path_env = os.environ.get("ELODIN_DB_PATH", "").strip()
    if db_path_env:
        return Path(db_path_env).resolve().parent
    return Path.cwd().resolve()


def main() -> None:
    el.monte_carlo.params_spec()

    if is_planning_mode():
        ensure_cranelift_backend()
        world, system = build_hover_world(dt_us=2000)
        world.run(
            system,
            simulation_rate=500.0,
            telemetry_rate=500.0,
            max_ticks=HORIZON_US // 2000,
            interactive=False,
            backend="cranelift",
        )
        return

    ensure_cranelift_backend()

    params = el.monte_carlo.params()
    meta = params.meta
    if not isinstance(meta, dict) or "case_file" not in meta:
        raise RuntimeError(f"missing required meta['case_file'] in Monte Carlo params.meta: {meta!r}")

    case_file = Path(str(meta["case_file"]))
    if not case_file.is_file():
        raise FileNotFoundError(f"meta.case_file does not exist: {case_file}")

    case = validate_case_dict(load_strict_json(case_file))
    run_dir = _resolve_run_dir()
    db_path_env = os.environ.get("ELODIN_DB_PATH", "").strip()
    db_path = Path(db_path_env).resolve() if db_path_env else None

    summary = evaluate_case(
        case,
        run_dir,
        db_path=db_path,
        managed_by_mc=True,
    )

    result_kwargs: dict[str, Any] = {
        "valid": bool(summary["valid"]),
        "passed": bool(summary["pass"]),
    }
    metrics = summary.get("metrics")
    if summary.get("valid") and isinstance(metrics, dict):
        result_kwargs["clearance_m"] = float(metrics["clearance_m"])
        result_kwargs["max_guidance_age_us"] = int(metrics["max_guidance_age_us"])

    el.monte_carlo.result(**result_kwargs)


if __name__ == "__main__":
    main()
