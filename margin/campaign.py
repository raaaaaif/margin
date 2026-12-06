"""Bounded 66-pair native Elodin v0.22.0 Monte Carlo campaign, minimum witness, and 1 ms refinements."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from margin.analysis import (
    check_repeatability,
    classify_pair,
    compare_refinement_branch,
    compare_refinement_pair,
    compute_minimum_witness,
    load_strict_json,
    should_refine_shorter_neighbor,
    validate_and_score_run_dir,
)
from margin.model import (
    DURATION_STEP_US,
    EVIDENCE_MODE,
    MAX_DURATION_US,
    MIN_DURATION_US,
    ONSET_US,
    CaseValidationError,
    make_case_dict,
)
from margin.run import (
    EXIT_INCOMPATIBLE,
    EXIT_INVALID,
    EXIT_OK,
    OverwriteRefusedError,
    _atomic_write_json,
    _atomic_write_text,
    _validate_out_path,
    evaluate_case,
)
from margin.runtime import (
    REPO_ROOT,
    IncompatibleRuntimeError,
    collect_environment,
    ensure_cranelift_backend,
    git_source_identity,
    resolve_tool_binary,
)

SCAN_SUMMARY_SCHEMA_ID = "margin.recovery.scan.v2"
DEFAULT_CASE_ID = "d0500"
HEADLINE_DURATION_US = 500_000
CAMPAIGN_SEED = 20261204
CAMPAIGN_WORKERS = 2
MIN_TIMEOUT_S = 30

_GRID_COLUMNS: tuple[str, ...] = (
    "case_id",
    "duration_us",
    "stage",
    "reference_policy",
    "candidate_policy",
)
_VALID_STAGES = frozenset({"coarse", "minimum_grid"})


@dataclass(frozen=True)
class GridPairSpec:
    """One paired duration point from contracts/experiment_grid.csv."""

    case_id: str
    duration_us: int
    stage: str
    reference_policy: str
    candidate_policy: str

    @property
    def reference_run_id(self) -> str:
        return f"{self.case_id}-reference-h2000-a00"

    @property
    def candidate_run_id(self) -> str:
        return f"{self.case_id}-candidate-h2000-a00"


def load_experiment_grid(
    grid_path: Path | None = None,
    *,
    expect_full_grid: bool = True,
) -> list[GridPairSpec]:
    """Load and validate the frozen 66-pair experiment grid CSV."""
    path = Path(grid_path) if grid_path is not None else (REPO_ROOT / "contracts" / "experiment_grid.csv")
    if not path.is_file():
        raise CaseValidationError(f"missing experiment grid CSV: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise CaseValidationError(f"empty experiment grid CSV: {path}") from exc
        if tuple(header) != _GRID_COLUMNS:
            raise CaseValidationError(
                f"experiment grid header mismatch: got {header!r}, expected {list(_GRID_COLUMNS)!r}"
            )

        specs: list[GridPairSpec] = []
        seen_case_ids: set[str] = set()
        seen_durations: set[int] = set()

        for row_idx, row in enumerate(reader, start=2):
            if len(row) != len(_GRID_COLUMNS):
                raise CaseValidationError(
                    f"experiment grid row {row_idx} has {len(row)} columns, expected {len(_GRID_COLUMNS)}"
                )
            case_id, dur_raw, stage, ref_pol, cand_pol = (col.strip() for col in row)
            try:
                duration_us = int(dur_raw)
            except ValueError as exc:
                raise CaseValidationError(
                    f"experiment grid row {row_idx} invalid duration_us {dur_raw!r}"
                ) from exc

            if (
                duration_us < MIN_DURATION_US
                or duration_us > MAX_DURATION_US
                or duration_us % DURATION_STEP_US != 0
            ):
                raise CaseValidationError(
                    f"experiment grid row {row_idx} duration_us={duration_us} out of frozen range"
                )
            expected_id = f"d{duration_us // 1000:04d}"
            if case_id != expected_id:
                raise CaseValidationError(
                    f"experiment grid row {row_idx} case_id={case_id!r} != {expected_id!r}"
                )
            if stage not in _VALID_STAGES:
                raise CaseValidationError(
                    f"experiment grid row {row_idx} invalid stage {stage!r}"
                )
            if ref_pol != "latest" or cand_pol != "fifo":
                raise CaseValidationError(
                    f"experiment grid row {row_idx} unexpected policies ({ref_pol!r}, {cand_pol!r})"
                )
            if case_id in seen_case_ids or duration_us in seen_durations:
                raise CaseValidationError(
                    f"duplicate pair in experiment grid row {row_idx}: {case_id} ({duration_us})"
                )
            seen_case_ids.add(case_id)
            seen_durations.add(duration_us)
            specs.append(
                GridPairSpec(
                    case_id=case_id,
                    duration_us=duration_us,
                    stage=stage,
                    reference_policy=ref_pol,
                    candidate_policy=cand_pol,
                )
            )

    specs.sort(key=lambda s: s.duration_us)

    if expect_full_grid:
        expected_coarse = list(range(0, 800_001, 20_000))
        expected_min_grid = list(range(10_000, 500_000, 20_000))
        actual_coarse = [s.duration_us for s in specs if s.stage == "coarse"]
        actual_min_grid = [s.duration_us for s in specs if s.stage == "minimum_grid"]
        if len(specs) != 66 or actual_coarse != expected_coarse or actual_min_grid != expected_min_grid:
            raise CaseValidationError(
                f"experiment grid does not match frozen 66-pair contract "
                f"(got total={len(specs)}, coarse={len(actual_coarse)}, minimum_grid={len(actual_min_grid)})"
            )

    return specs


def compute_campaign_timeout_s(observed_probe_wall_s: float) -> int:
    """Compute per-run campaign timeout from observed wall time: max(30, ceil(3 * wall_s))."""
    if not isinstance(observed_probe_wall_s, (int, float)) or isinstance(observed_probe_wall_s, bool):
        raise CaseValidationError(f"observed_probe_wall_s must be numeric, got {observed_probe_wall_s!r}")
    if not math.isfinite(float(observed_probe_wall_s)) or float(observed_probe_wall_s) < 0.0:
        raise CaseValidationError(f"observed_probe_wall_s must be finite >= 0, got {observed_probe_wall_s!r}")
    return max(MIN_TIMEOUT_S, math.ceil(3.0 * float(observed_probe_wall_s)))


def _ensure_within(base_dir: Path, target: Path) -> Path:
    resolved_base = base_dir.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise CaseValidationError(
            f"path {resolved_target} escapes output root {resolved_base}"
        ) from exc
    return resolved_target


def _check_scan_out_not_completed(out_dir: Path) -> None:
    if out_dir.exists() and not out_dir.is_dir():
        raise OverwriteRefusedError(f"output path exists and is not a directory: {out_dir}")
    scan_summary = out_dir / "scan_summary.json"
    if scan_summary.exists():
        raise OverwriteRefusedError(
            f"refusing to overwrite existing completed scan at {scan_summary}"
        )
    repair_summary = out_dir / "repair" / "margin" / "summary.json"
    if repair_summary.exists():
        raise OverwriteRefusedError(
            f"refusing to overwrite existing repair evidence at {repair_summary}"
        )
    for sub in ("runs", "refinements"):
        sub_dir = out_dir / sub
        if sub_dir.is_dir():
            for existing in sub_dir.glob("*/margin/summary.json"):
                raise OverwriteRefusedError(
                    f"refusing to overwrite existing scan evidence at {existing}"
                )


def materialize_campaign_plan(
    out_dir: Path,
    grid: Sequence[GridPairSpec],
    *,
    timeout_s: int,
    workers: int = CAMPAIGN_WORKERS,
    seed: int = CAMPAIGN_SEED,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Write immutable case JSONs, plan.csv, and campaign.toml under out_dir."""
    root = (repo_root or REPO_ROOT).resolve()
    out_resolved = _validate_out_path(Path(out_dir))
    if not grid:
        raise CaseValidationError("experiment grid must contain at least one pair")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, int) or timeout_s < MIN_TIMEOUT_S:
        raise CaseValidationError(f"timeout_s must be integer >= {MIN_TIMEOUT_S}, got {timeout_s!r}")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise CaseValidationError(f"workers must be integer >= 1, got {workers!r}")

    score_hook = (root / "hooks" / "score.py").resolve()
    if not score_hook.is_file():
        raise IncompatibleRuntimeError(f"missing native post_run score hook: {score_hook}")

    cases_dir = _ensure_within(out_resolved, out_resolved / "cases")
    cases_dir.mkdir(parents=True, exist_ok=True)

    # Order Stage 1 (coarse) first, then Stage 2 (minimum_grid), ascending duration within each.
    stage_order = {"coarse": 0, "minimum_grid": 1}
    ordered_pairs = sorted(grid, key=lambda p: (stage_order.get(p.stage, 99), p.duration_us))

    plan_rows: list[dict[str, str]] = []
    case_paths_by_run_id: dict[str, Path] = {}

    for pair in ordered_pairs:
        for role, policy in (("reference", pair.reference_policy), ("candidate", pair.candidate_policy)):
            case = make_case_dict(
                role=role,
                duration_us=pair.duration_us,
                physics_dt_us=2000,
                policy=policy,
                attempt=0,
            )
            run_id = case["run_id"]
            if run_id in case_paths_by_run_id:
                raise CaseValidationError(f"duplicate run_id in campaign plan: {run_id}")
            case_path = _ensure_within(cases_dir, cases_dir / f"{run_id}.json")
            _atomic_write_json(case_path, case)
            case_paths_by_run_id[run_id] = case_path
            plan_rows.append(
                {
                    "run_id": run_id,
                    "seed": str(seed),
                    "meta.case_file": str(case_path),
                    "meta.pair_id": pair.case_id,
                    "meta.role": role,
                }
            )

    plan_csv_path = _ensure_within(out_resolved, out_resolved / "plan.csv")
    plan_lines = ["run_id,seed,meta.case_file,meta.pair_id,meta.role"]
    for row in plan_rows:
        plan_lines.append(
            f"{row['run_id']},{row['seed']},{row['meta.case_file']},{row['meta.pair_id']},{row['meta.role']}"
        )
    _atomic_write_text(plan_csv_path, "\n".join(plan_lines) + "\n")

    campaign_toml_path = _ensure_within(out_resolved, out_resolved / "campaign.toml")
    campaign_toml_text = (
        "\n".join(
            [
                f"workers = {workers}",
                f'timeout = "{timeout_s}s"',
                "retries = 0",
                "continue_on_error = true",
                "fail_on_run_errors = false",
                'scratch_dir = "off"',
                "",
                "[resources]",
                'bind_ip = "127.0.0.1"',
                'db_port = "auto"',
                "",
                "[resources.ports]",
                "",
                "[retention]",
                'keep_run_db = "never"',
                "compact_run_db = true",
                "prune_on_pass = []",
                "prune_on_fail = []",
                "",
                "[hooks]",
                f"post_run = {json.dumps(score_hook.as_posix())}",
            ]
        )
        + "\n"
    )
    _atomic_write_text(campaign_toml_path, campaign_toml_text)

    return {
        "cases_dir": cases_dir,
        "plan_csv": plan_csv_path,
        "campaign_toml": campaign_toml_path,
        "rows": plan_rows,
        "case_paths_by_run_id": case_paths_by_run_id,
    }


def _build_native_mc_env(repo_root: Path) -> dict[str, str]:
    ensure_cranelift_backend()
    env = dict(os.environ)
    tools_bin = str((repo_root / ".tools" / "bin").resolve())
    venv_bin = str(Path(sys.executable).resolve().parent)
    existing_path = env.get("PATH", "")
    path_parts = [p for p in existing_path.split(os.pathsep) if p]
    prefix = [p for p in (venv_bin, tools_bin) if p not in path_parts]
    env["PATH"] = os.pathsep.join([*prefix, *path_parts])
    env.pop("ELODIN_MONTE_CARLO_PLANNING", None)
    return env


def run_native_monte_carlo(
    out_dir: Path,
    plan_csv: Path,
    campaign_toml: Path,
    *,
    total_rows: int,
    timeout_s: int,
    workers: int = CAMPAIGN_WORKERS,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Execute official `elodin monte-carlo run` using an argv array (never a shell string)."""
    root = (repo_root or REPO_ROOT).resolve()
    sim_entry = (root / "sim_entry.py").resolve()
    if not sim_entry.is_file():
        raise IncompatibleRuntimeError(f"missing native Monte Carlo entrypoint: {sim_entry}")

    elodin_bin = resolve_tool_binary("elodin", root)
    env = _build_native_mc_env(root)

    argv = [
        str(elodin_bin),
        "monte-carlo",
        "run",
        str(sim_entry),
        "--plan",
        str(Path(plan_csv).resolve()),
        "--campaign",
        str(Path(campaign_toml).resolve()),
        "--out",
        str(Path(out_dir).resolve()),
    ]
    outer_timeout = max(600, math.ceil(total_rows / max(1, workers)) * timeout_s + 120)

    t0 = time.perf_counter()
    proc = subprocess.run(
        argv,
        env=env,
        capture_output=True,
        text=True,
        timeout=outer_timeout,
        shell=False,
    )
    wall_s = time.perf_counter() - t0
    return {
        "argv": argv,
        "returncode": int(proc.returncode),
        "wall_s": round(wall_s, 4),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _inspect_post_run_hook(run_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    """Verify native post_run_result.json presence, explicit booleans, and summary agreement."""
    hook_path = run_dir / "post_run_result.json"
    if not hook_path.is_file():
        return {
            "present": False,
            "ok": False,
            "valid": None,
            "pass": None,
            "error": "missing post_run_result.json",
        }
    try:
        payload = load_strict_json(hook_path)
    except Exception as exc:
        return {
            "present": True,
            "ok": False,
            "valid": None,
            "pass": None,
            "error": f"invalid post_run_result.json: {exc}",
        }
    if not isinstance(payload, dict):
        return {
            "present": True,
            "ok": False,
            "valid": None,
            "pass": None,
            "error": "post_run_result.json is not a JSON object",
        }
    h_valid = payload.get("valid")
    h_pass = payload.get("pass")
    if not isinstance(h_valid, bool) or not isinstance(h_pass, bool):
        return {
            "present": True,
            "ok": False,
            "valid": h_valid if isinstance(h_valid, bool) else None,
            "pass": h_pass if isinstance(h_pass, bool) else None,
            "error": "post_run_result.json missing explicit boolean valid/pass",
        }
    expected_valid = bool(summary.get("valid") and summary.get("complete"))
    expected_pass = bool(summary.get("pass"))
    if h_valid is not expected_valid or h_pass is not expected_pass:
        return {
            "present": True,
            "ok": False,
            "valid": h_valid,
            "pass": h_pass,
            "error": (
                f"post_run_result.json (valid={h_valid}, pass={h_pass}) disagrees with "
                f"summary.json (valid={expected_valid}, pass={expected_pass})"
            ),
        }
    return {
        "present": True,
        "ok": True,
        "valid": h_valid,
        "pass": h_pass,
        "error": None,
    }


def collect_campaign_pairs(
    out_dir: Path,
    grid: Sequence[GridPairSpec],
    *,
    require_hook_results: bool = True,
    expected_source: dict[str, Any] | None = None,
    expected_environment: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Validate and classify every expected pair/role under out_dir/runs/ regardless of MC exit code."""
    out_resolved = Path(out_dir).resolve()
    ordered_grid = sorted(grid, key=lambda p: p.duration_us)

    pair_records: list[dict[str, Any]] = []
    pair_details: list[dict[str, Any]] = []
    all_valid = True

    for spec in ordered_grid:
        ref_rel = f"runs/{spec.reference_run_id}"
        cand_rel = f"runs/{spec.candidate_run_id}"
        ref_dir = out_resolved / ref_rel
        cand_dir = out_resolved / cand_rel

        detail = classify_pair(ref_dir, cand_dir)
        # Ensure case_id and duration_us reflect the expected grid point even if missing on disk.
        detail["case_id"] = spec.case_id
        detail["duration_us"] = spec.duration_us
        detail["stage"] = spec.stage
        detail["reference_run_dir"] = ref_rel
        detail["candidate_run_dir"] = cand_rel

        ref_sum = detail["reference"]
        cand_sum = detail["candidate"]

        # Verify expected run_id and campaign-wide source/environment identity.
        if detail["valid"] and detail["compatible"]:
            if (
                ref_sum.get("run_id") != spec.reference_run_id
                or cand_sum.get("run_id") != spec.candidate_run_id
            ):
                detail["classification"] = "INCOMPARABLE"
                detail["compatible"] = False
                detail["valid"] = False
                detail["reason"] = (
                    f"run_id mismatch: got ({ref_sum.get('run_id')!r}, {cand_sum.get('run_id')!r}), "
                    f"expected ({spec.reference_run_id!r}, {spec.candidate_run_id!r})"
                )
            elif expected_source is not None and (
                ref_sum.get("source") != expected_source or cand_sum.get("source") != expected_source
            ):
                detail["classification"] = "INCOMPARABLE"
                detail["compatible"] = False
                detail["valid"] = False
                detail["reason"] = "pair source revision disagrees with campaign source identity"
            elif expected_environment is not None and (
                ref_sum.get("environment") != expected_environment
                or cand_sum.get("environment") != expected_environment
            ):
                detail["classification"] = "INCOMPARABLE"
                detail["compatible"] = False
                detail["valid"] = False
                detail["reason"] = "pair environment disagrees with campaign environment identity"

        ref_hook = _inspect_post_run_hook(ref_dir, ref_sum)
        cand_hook = _inspect_post_run_hook(cand_dir, cand_sum)
        hooks_ok = bool(ref_hook["ok"] and cand_hook["ok"])
        if require_hook_results and not hooks_ok:
            all_valid = False

        if not (detail["valid"] and detail["compatible"]):
            all_valid = False

        ref_metrics = ref_sum.get("metrics") if isinstance(ref_sum.get("metrics"), dict) else None
        cand_metrics = cand_sum.get("metrics") if isinstance(cand_sum.get("metrics"), dict) else None

        pair_records.append(
            {
                "case_id": spec.case_id,
                "duration_us": spec.duration_us,
                "stage": spec.stage,
                "classification": detail["classification"],
                "reference_run_dir": ref_rel,
                "candidate_run_dir": cand_rel,
                "reference_overall": ref_sum["overall"],
                "candidate_overall": cand_sum["overall"],
                "reference_clearance_m": (
                    float(ref_metrics["clearance_m"]) if ref_metrics is not None else None
                ),
                "candidate_clearance_m": (
                    float(cand_metrics["clearance_m"]) if cand_metrics is not None else None
                ),
                "reference_max_guidance_age_us": (
                    int(ref_metrics["max_guidance_age_us"]) if ref_metrics is not None else None
                ),
                "candidate_max_guidance_age_us": (
                    int(cand_metrics["max_guidance_age_us"]) if cand_metrics is not None else None
                ),
                "valid": bool(detail["valid"] and (hooks_ok or not require_hook_results)),
                "compatible": bool(detail["compatible"]),
                "hooks_ok": hooks_ok,
                "reason": detail["reason"]
                or (
                    None
                    if (hooks_ok or not require_hook_results)
                    else f"hook mismatch: ref={ref_hook['error']!r}, cand={cand_hook['error']!r}"
                ),
            }
        )
        pair_details.append(detail)

    return pair_records, pair_details, all_valid


def _evaluate_case_clean_db(case: dict[str, Any], run_root: Path) -> tuple[dict[str, Any], float]:
    """Run evaluate_case with an ephemeral DB directory so no uncompacted sparse db/ lingers."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="margin-db-") as tmp_db_parent:
        summary = evaluate_case(
            case,
            run_root,
            db_path=Path(tmp_db_parent) / "db",
            managed_by_mc=False,
        )
    wall_s = time.perf_counter() - t0
    return summary, wall_s


def _run_pair_refinement(
    out_dir: Path,
    *,
    case_id: str,
    duration_us: int,
    baseline_ref_rel: str,
    baseline_cand_rel: str,
    trigger_reason: str | None = None,
) -> dict[str, Any]:
    """Execute 1 ms reference + candidate refinements for one pair and compare vs 2 ms baseline."""
    ref_case = make_case_dict(
        role="reference",
        duration_us=duration_us,
        physics_dt_us=1000,
        policy="latest",
        attempt=0,
    )
    cand_case = make_case_dict(
        role="candidate",
        duration_us=duration_us,
        physics_dt_us=1000,
        policy="fifo",
        attempt=0,
    )
    ref_rel = f"refinements/{ref_case['run_id']}"
    cand_rel = f"refinements/{cand_case['run_id']}"
    ref_1ms_dir = _ensure_within(out_dir, out_dir / ref_rel)
    cand_1ms_dir = _ensure_within(out_dir, out_dir / cand_rel)

    _evaluate_case_clean_db(ref_case, ref_1ms_dir)
    _evaluate_case_clean_db(cand_case, cand_1ms_dir)

    cmp_res = compare_refinement_pair(
        out_dir / baseline_ref_rel,
        out_dir / baseline_cand_rel,
        ref_1ms_dir,
        cand_1ms_dir,
    )

    record: dict[str, Any] = {
        "case_id": case_id,
        "duration_us": duration_us,
        "reference_run_dir": ref_rel,
        "candidate_run_dir": cand_rel,
        "baseline_reference_run_dir": baseline_ref_rel,
        "baseline_candidate_run_dir": baseline_cand_rel,
        **cmp_res,
    }
    if trigger_reason is not None:
        record["trigger_reason"] = trigger_reason
    return record


def run_scan(
    out_dir: Path,
    *,
    grid: Sequence[GridPairSpec] | None = None,
    workers: int = CAMPAIGN_WORKERS,
    run_repair: bool = True,
    run_refinements: bool = True,
    repo_root: Path | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], int]:
    """Execute the complete bounded scan, distinct 500 ms repair, minimum witness, and refinements."""
    root = (repo_root or REPO_ROOT).resolve()
    ensure_cranelift_backend()
    env_record = collect_environment(root, strict_pin=True)
    source_record = git_source_identity(root)

    out_resolved = _validate_out_path(Path(out_dir))
    _check_scan_out_not_completed(out_resolved)

    resolved_grid = (
        list(grid)
        if grid is not None
        else load_experiment_grid(root / "contracts" / "experiment_grid.csv", expect_full_grid=True)
    )
    if not resolved_grid:
        raise CaseValidationError("scan grid cannot be empty")

    # Pre-verify required binaries and entrypoints before mutating out_dir.
    resolve_tool_binary("elodin", root)
    if not (root / "sim_entry.py").is_file():
        raise IncompatibleRuntimeError(f"missing sim_entry.py under {root}")
    if not (root / "hooks" / "score.py").is_file():
        raise IncompatibleRuntimeError(f"missing hooks/score.py under {root}")

    t_scan_start = time.perf_counter()
    out_resolved.mkdir(parents=True, exist_ok=True)

    # 1. Execute distinct 500 ms repaired-latest attempt first to also measure real host wall time
    #    for `timeout_s = max(30, ceil(3 * observed_probe_wall_s))` with zero extra probe branches.
    repair_summary_obj: dict[str, Any] | None = None
    repair_wall_s: float | None = None
    repair_branches = 0
    if run_repair:
        repair_case = make_case_dict(
            role="repair",
            duration_us=HEADLINE_DURATION_US,
            physics_dt_us=2000,
            policy="latest",
            attempt=0,
        )
        repair_dir = _ensure_within(out_resolved, out_resolved / "repair")
        repair_summary_obj, repair_wall_s = _evaluate_case_clean_db(repair_case, repair_dir)
        repair_branches = 1
        timeout_s = compute_campaign_timeout_s(repair_wall_s)
        if verbose:
            clr_m = (
                repair_summary_obj["metrics"]["clearance_m"]
                if repair_summary_obj.get("metrics")
                else None
            )
            clr_s = f"{clr_m * 1000.0:+.3f} mm" if clr_m is not None else "N/A"
            print(
                f"[repair  ] {repair_case['run_id']} overall={repair_summary_obj['overall']} "
                f"clearance={clr_s} wall={repair_wall_s:.2f}s -> mc timeout={timeout_s}s"
            )
    else:
        timeout_s = MIN_TIMEOUT_S

    # 2. Materialize immutable case JSONs, plan.csv, and campaign.toml.
    plan_info = materialize_campaign_plan(
        out_resolved,
        resolved_grid,
        timeout_s=timeout_s,
        workers=workers,
        seed=CAMPAIGN_SEED,
        repo_root=root,
    )

    # 3. Execute real native `elodin monte-carlo run`.
    if verbose:
        print(
            f"[scan    ] launching elodin monte-carlo run: {len(resolved_grid)} pairs "
            f"({len(plan_info['rows'])} branches), workers={workers}, timeout={timeout_s}s"
        )
    mc_exec = run_native_monte_carlo(
        out_resolved,
        plan_info["plan_csv"],
        plan_info["campaign_toml"],
        total_rows=len(plan_info["rows"]),
        timeout_s=timeout_s,
        workers=workers,
        repo_root=root,
    )
    if verbose:
        print(
            f"[scan    ] native monte-carlo finished: rc={mc_exec['returncode']} "
            f"wall={mc_exec['wall_s']:.2f}s"
        )

    # 4. Authoritatively collect & validate EVERY expected pair/role even if MC exited 0.
    pair_records, pair_details, all_pairs_valid = collect_campaign_pairs(
        out_resolved,
        resolved_grid,
        require_hook_results=True,
        expected_source=source_record,
        expected_environment=env_record,
    )
    pair_detail_by_case = {p["case_id"]: p for p in pair_details}
    pair_detail_by_dur = {p["duration_us"]: p for p in pair_details}

    # 5. Exhaustive 0..500 ms (10 ms grid) minimum witness.
    minimum = compute_minimum_witness(pair_details)
    if verbose:
        print(f"[minimum ] status={minimum['status']} | {minimum['label']}")

    # 6. Validate distinct repair repeatability vs d0500 reference.
    repair_record: dict[str, Any] | None = None
    repair_valid_and_repeatable = True
    if run_repair:
        assert repair_summary_obj is not None
        repair_dir = out_resolved / "repair"
        ref_500_detail = pair_detail_by_case.get(DEFAULT_CASE_ID)
        if ref_500_detail is not None:
            rep_check = check_repeatability(
                out_resolved / ref_500_detail["reference_run_dir"],
                repair_dir,
            )
        else:
            rep_check = {
                "passed": False,
                "max_pos_diff_m": None,
                "max_vel_diff_mps": None,
                "max_roll_diff_rad": None,
                "reason": f"missing baseline {DEFAULT_CASE_ID} pair in scan grid",
            }
        # Revalidate repair on disk with hash verification for authoritative status.
        revalidated_repair = validate_and_score_run_dir(repair_dir, check_hashes=True)
        repair_ok = bool(revalidated_repair["complete"] and revalidated_repair["valid"])
        repeat_ok = bool(rep_check["passed"])
        repair_valid_and_repeatable = repair_ok and repeat_ok
        rep_metrics = (
            revalidated_repair["metrics"]
            if isinstance(revalidated_repair.get("metrics"), dict)
            else None
        )
        repair_record = {
            "case_id": DEFAULT_CASE_ID,
            "run_id": revalidated_repair["run_id"],
            "run_dir": "repair",
            "valid": repair_ok,
            "pass": bool(revalidated_repair["pass"]),
            "overall": revalidated_repair["overall"],
            "clearance_m": float(rep_metrics["clearance_m"]) if rep_metrics is not None else None,
            "max_guidance_age_us": (
                int(rep_metrics["max_guidance_age_us"]) if rep_metrics is not None else None
            ),
            "repeatability": {
                "ok": repeat_ok,
                "max_pos_diff_m": rep_check["max_pos_diff_m"],
                "max_vel_diff_mps": rep_check["max_vel_diff_mps"],
                "max_roll_diff_rad": rep_check["max_roll_diff_rad"],
                "reason": rep_check["reason"],
            },
        }
        if verbose:
            print(
                f"[repeat  ] repair vs d0500 reference ok={repeat_ok} "
                f"diffs=({rep_check['max_pos_diff_m']}, {rep_check['max_vel_diff_mps']}, {rep_check['max_roll_diff_rad']})"
            )

    # 7. Execute required 1 ms physics refinements (+ conditional shorter neighbor).
    refinement_branches = 0
    conditional_neighbor_refinements = 0
    reused_branches = 0
    refinements_section: dict[str, Any]
    refinements_passed = True

    if run_refinements:
        refinements_dir = _ensure_within(out_resolved, out_resolved / "refinements")
        refinements_dir.mkdir(parents=True, exist_ok=True)

        # 7a. Nominal d0000 (1 branch: role=nominal, policy=latest, dt=1000 us)
        nom_case = make_case_dict(
            role="nominal",
            duration_us=0,
            physics_dt_us=1000,
            policy="latest",
            attempt=0,
        )
        nom_rel = f"refinements/{nom_case['run_id']}"
        nom_dir = _ensure_within(out_resolved, out_resolved / nom_rel)
        _evaluate_case_clean_db(nom_case, nom_dir)
        refinement_branches += 1

        d0000_detail = pair_detail_by_case.get("d0000")
        if d0000_detail is not None:
            nom_cmp = compare_refinement_branch(
                out_resolved / d0000_detail["reference_run_dir"],
                nom_dir,
            )
            nom_baseline_rel = d0000_detail["reference_run_dir"]
        else:
            nom_cmp = {
                "passed": False,
                "valid": False,
                "compatible": False,
                "reason": "missing d0000 baseline in scan grid",
            }
            nom_baseline_rel = None

        nominal_record: dict[str, Any] = {
            "case_id": "d0000",
            "duration_us": 0,
            "run_dir": nom_rel,
            "baseline_run_dir": nom_baseline_rel,
            **nom_cmp,
        }

        # 7b. Headline d0500 pair (2 branches: reference + candidate, dt=1000 us)
        d0500_detail = pair_detail_by_case.get(DEFAULT_CASE_ID)
        if d0500_detail is not None:
            headline_record = _run_pair_refinement(
                out_resolved,
                case_id=DEFAULT_CASE_ID,
                duration_us=HEADLINE_DURATION_US,
                baseline_ref_rel=d0500_detail["reference_run_dir"],
                baseline_cand_rel=d0500_detail["candidate_run_dir"],
            )
            refinement_branches += 2
        else:
            headline_record = {
                "case_id": DEFAULT_CASE_ID,
                "duration_us": HEADLINE_DURATION_US,
                "passed": False,
                "reason": f"missing {DEFAULT_CASE_ID} baseline in scan grid",
            }

        # 7c. Selected minimum pair (ONLY when minimum is CONFIRMED!) + conditional shorter neighbor
        minimum_ref_record: dict[str, Any] | None = None
        neighbor_ref_record: dict[str, Any] | None = None

        if minimum["status"] == "CONFIRMED" and minimum["duration_us"] is not None:
            min_d_us = int(minimum["duration_us"])
            min_case_id = f"d{min_d_us // 1000:04d}"
            min_detail = pair_detail_by_dur.get(min_d_us)

            if min_d_us == HEADLINE_DURATION_US and headline_record.get("reference_run_dir"):
                minimum_ref_record = {
                    **headline_record,
                    "reused_from_headline": True,
                }
                reused_branches += 2
            elif min_detail is not None:
                minimum_ref_record = _run_pair_refinement(
                    out_resolved,
                    case_id=min_case_id,
                    duration_us=min_d_us,
                    baseline_ref_rel=min_detail["reference_run_dir"],
                    baseline_cand_rel=min_detail["candidate_run_dir"],
                )
                minimum_ref_record["reused_from_headline"] = False
                refinement_branches += 2
            else:
                minimum_ref_record = {
                    "case_id": min_case_id,
                    "duration_us": min_d_us,
                    "reused_from_headline": False,
                    "passed": False,
                    "reason": f"missing {min_case_id} baseline in scan grid",
                }

            # Conditional shorter neighbor refinement if selected min or neighbor is near a guard.
            if min_detail is not None and min_d_us >= DURATION_STEP_US:
                nb_d_us = min_d_us - DURATION_STEP_US
                nb_case_id = f"d{nb_d_us // 1000:04d}"
                nb_detail = pair_detail_by_dur.get(nb_d_us)
                need_nb, nb_reason = should_refine_shorter_neighbor(min_detail, nb_detail)
                if need_nb and nb_detail is not None:
                    neighbor_ref_record = _run_pair_refinement(
                        out_resolved,
                        case_id=nb_case_id,
                        duration_us=nb_d_us,
                        baseline_ref_rel=nb_detail["reference_run_dir"],
                        baseline_cand_rel=nb_detail["candidate_run_dir"],
                        trigger_reason=nb_reason,
                    )
                    conditional_neighbor_refinements += 2

        refinements_passed = bool(
            nominal_record.get("passed")
            and headline_record.get("passed")
            and (
                minimum["status"] == "NONE"
                or (
                    minimum["status"] == "CONFIRMED"
                    and minimum_ref_record is not None
                    and bool(minimum_ref_record.get("passed"))
                )
            )
            and (neighbor_ref_record is None or bool(neighbor_ref_record.get("passed")))
        )

        refinements_section = {
            "passed": refinements_passed,
            "nominal": nominal_record,
            "headline": headline_record,
            "minimum": minimum_ref_record,
            "minimum_neighbor": neighbor_ref_record,
        }
        if verbose:
            min_diff_mm = (
                f"{minimum_ref_record['max_clearance_diff_m'] * 1000.0:.4f} mm"
                if minimum_ref_record and minimum_ref_record.get("max_clearance_diff_m") is not None
                else "N/A"
            )
            nb_status = (
                f"{neighbor_ref_record['case_id']} passed={neighbor_ref_record['passed']} "
                f"(max_diff={neighbor_ref_record['max_clearance_diff_m'] * 1000.0:.4f} mm)"
                if neighbor_ref_record and neighbor_ref_record.get("max_clearance_diff_m") is not None
                else "not required"
            )
            print(
                f"[refine  ] passed={refinements_passed} | "
                f"nominal={nominal_record.get('passed')} | "
                f"headline={headline_record.get('passed')} | "
                f"minimum={minimum_ref_record.get('passed') if minimum_ref_record else None} (max_diff={min_diff_mm}) | "
                f"neighbor={nb_status}"
            )
    else:
        refinements_section = {
            "passed": True,
            "nominal": None,
            "headline": None,
            "minimum": None,
            "minimum_neighbor": None,
        }

    sweep_branches = 2 * len(resolved_grid)
    total_executed = (
        sweep_branches + repair_branches + refinement_branches + conditional_neighbor_refinements
    )
    total_wall_s = time.perf_counter() - t_scan_start

    scan_summary: dict[str, Any] = {
        "schema": SCAN_SUMMARY_SCHEMA_ID,
        "onset_us": ONSET_US,
        "evidence_mode": EVIDENCE_MODE,
        "default_case_id": DEFAULT_CASE_ID,
        "source": source_record,
        "environment": env_record,
        "execution_counts": {
            "sweep_pairs": len(resolved_grid),
            "sweep_branches": sweep_branches,
            "repair_branches": repair_branches,
            "refinement_branches": refinement_branches,
            "conditional_neighbor_refinements": conditional_neighbor_refinements,
            "reused_branches": reused_branches,
            "total_executed_branches": total_executed,
        },
        "campaign_runtime": {
            "workers": workers,
            "seed": CAMPAIGN_SEED,
            "timeout_s": timeout_s,
            "observed_probe_wall_s": round(repair_wall_s, 4) if repair_wall_s is not None else None,
            "mc_returncode": mc_exec["returncode"],
            "mc_wall_s": mc_exec["wall_s"],
            "total_wall_s": round(total_wall_s, 4),
        },
        "pairs": pair_records,
        "minimum": minimum,
        "repair": repair_record,
        "refinements": refinements_section,
    }

    scan_summary_path = _ensure_within(out_resolved, out_resolved / "scan_summary.json")
    _atomic_write_json(scan_summary_path, scan_summary)

    structurally_valid = (
        mc_exec["returncode"] == 0
        and all_pairs_valid
        and (not run_repair or repair_valid_and_repeatable)
        and (not run_refinements or refinements_passed)
    )
    rc = EXIT_OK if structurally_valid else EXIT_INVALID
    return scan_summary, rc


def cli_scan(args: Namespace) -> int:
    """Implementation of `margin scan --out <dir>`."""
    try:
        _, rc = run_scan(Path(args.out), verbose=True)
        return rc
    except (CaseValidationError, IncompatibleRuntimeError, OverwriteRefusedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCOMPATIBLE
