"""Authoritative on-disk evidence validation, scoring, pair classification, and minimum witness."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import deque
from pathlib import Path
from typing import Any, Sequence

from margin import ELODIN_RELEASE, UPSTREAM_COMMIT
from margin.model import (
    ALTITUDE_MAX_M,
    ALTITUDE_MIN_M,
    ATTITUDE_PERIOD_US,
    BOUNDARY_HALF_WIDTH_M,
    DURATION_STEP_US,
    EVIDENCE_MODE,
    EXCLUSION_RADIUS_M,
    FIFO_CAPACITY,
    GUIDANCE_KD_Y,
    GUIDANCE_KD_Z,
    GUIDANCE_KP_Y,
    GUIDANCE_KP_Z,
    GUIDANCE_PERIOD_US,
    HORIZONTAL_ACCEL_LIMIT_MPS2,
    HORIZON_US,
    HOVER_ROTOR_THRUST_N,
    OBSERVATION_PERIOD_US,
    ONSET_US,
    POSITION_GUARD_M,
    RECOVERY_POSITION_LIMIT_M,
    RECOVERY_SPEED_LIMIT_MPS,
    RECOVERY_START_US,
    SERVICE_US,
    SPEED_GUARD_MPS,
    TILT_GUARD_RAD,
    TILT_LIMIT_RAD,
    VALID_ROLES,
    VERTICAL_FEEDBACK_LIMIT_MPS2,
    CaseValidationError,
    validate_case_dict,
)
from margin.runtime import (
    REPO_ROOT,
    collect_environment,
    git_source_identity,
)

SUMMARY_SCHEMA_ID = "margin.recovery.summary.v2"

PLANAR_INVARIANT_TOL = 1e-9
QUATERNION_NORM_TOL = 1e-8
ROLL_DERIVED_TOL = 1e-9
CAPTURE_PAYLOAD_TOL = 1e-12
CLEARANCE_CONSISTENCY_TOL = 1e-12
COMMAND_CONSISTENCY_TOL = 1e-12
SUMMARY_FLOAT_TOL = 1e-12

REPEATABILITY_POS_TOL_M = 1e-8
REPEATABILITY_VEL_TOL_MPS = 1e-8
REPEATABILITY_ROLL_TOL_RAD = 1e-8

REFINEMENT_CLEARANCE_DIFF_TOL_M = 0.001
NEIGHBOR_REFINEMENT_GUARD_FACTOR = 2.0

MINIMUM_GRID_START_US = 0
MINIMUM_GRID_END_US = 500_000
MINIMUM_GRID_STEP_US = DURATION_STEP_US

TRACE_COLUMNS: tuple[str, ...] = (
    "step",
    "t_us",
    "x_m",
    "y_m",
    "z_m",
    "vx_mps",
    "vy_mps",
    "vz_mps",
    "qx",
    "qy",
    "qz",
    "qw",
    "wx_radps",
    "wy_radps",
    "wz_radps",
    "roll_rad",
    "rotor_plus_n",
    "rotor_minus_n",
    "command_plus_n",
    "command_minus_n",
    "applied_command_id",
    "applied_observation_id",
    "clearance_m",
)

_HEX64_RE = re.compile(r"\A[a-f0-9]{64}\Z")
_COMMIT_RE = re.compile(r"\A(?:[a-f0-9]{40}|uncommitted)\Z")
_STRICT_INT_STR_RE = re.compile(r"\A-?[0-9]+\Z")

_EVENT_KEYS_BY_KIND: dict[str, frozenset[str]] = {
    "capture": frozenset(
        {"event_seq", "t_us", "kind", "observation_id", "position_m", "velocity_mps"}
    ),
    "replace": frozenset(
        {"event_seq", "t_us", "kind", "old_observation_id", "new_observation_id"}
    ),
    "start": frozenset({"event_seq", "t_us", "kind", "observation_id", "required_service_us"}),
    "ready": frozenset({"event_seq", "t_us", "kind", "observation_id"}),
    "guidance": frozenset(
        {
            "event_seq",
            "t_us",
            "kind",
            "guidance_id",
            "observation_id",
            "desired_roll_rad",
            "desired_total_thrust_n",
        }
    ),
    "command": frozenset(
        {
            "event_seq",
            "t_us",
            "kind",
            "command_id",
            "guidance_id",
            "observation_id",
            "command_plus_n",
            "command_minus_n",
            "saturated",
        }
    ),
}

# Exact Section 4 intra-tick boundary order
_EVENT_KIND_RANK: dict[str, int] = {
    "ready": 0,
    "capture": 1,
    "replace": 2,
    "start": 3,
    "guidance": 4,
    "command": 5,
}

PAIR_CLASSIFICATIONS: tuple[str, ...] = (
    "BOTH_PASS",
    "CLEARANCE_REGRESSION",
    "OTHER_REGRESSION",
    "BOTH_FAIL",
    "REFERENCE_ONLY_FAIL",
    "INCONCLUSIVE",
    "INVALID",
    "INCOMPARABLE",
)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not permitted: {token!r}")


def loads_strict_json(text: str) -> Any:
    """Parse JSON while strictly rejecting NaN, Infinity, and -Infinity."""
    return json.loads(text, parse_constant=_reject_json_constant)


def load_strict_json(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file while strictly rejecting non-finite constants."""
    return loads_strict_json(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    """Compute raw-byte SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return sha256_file(path)
    except OSError:
        return None


def requirement_verdict(value: float, guard: float) -> str:
    """Classify a requirement margin against its symmetric guard band."""
    if value > guard:
        return "PASS"
    if value < -guard:
        return "FAIL"
    return "INCONCLUSIVE"


def _zero_counts() -> dict[str, int]:
    return {
        "state_rows": 0,
        "captures": 0,
        "guidance_calls": 0,
        "attitude_commands": 0,
        "starts": 0,
        "completions": 0,
        "replacements": 0,
    }


def _validate_source_record(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return "source must be a JSON object"
    expected = {"implementation_commit", "dirty", "upstream_commit"}
    if set(obj.keys()) != expected:
        return f"source keys mismatch: got {sorted(obj.keys())}"
    commit = obj["implementation_commit"]
    if not isinstance(commit, str) or not _COMMIT_RE.match(commit):
        return f"invalid source.implementation_commit {commit!r}"
    if not isinstance(obj["dirty"], bool):
        return f"source.dirty must be bool, got {obj['dirty']!r}"
    if obj["upstream_commit"] != UPSTREAM_COMMIT:
        return f"source.upstream_commit mismatch: {obj['upstream_commit']!r}"
    return None


def _validate_environment_record(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return "environment must be a JSON object"
    expected = {
        "python",
        "platform",
        "architecture",
        "sdk",
        "cli",
        "db",
        "backend",
        "lock_sha256",
    }
    if set(obj.keys()) != expected:
        return f"environment keys mismatch: got {sorted(obj.keys())}"
    for key in ("python", "platform", "architecture", "sdk", "cli", "db"):
        val = obj[key]
        if not isinstance(val, str) or not val:
            return f"environment.{key} must be a non-empty string"
    if not obj["sdk"].startswith(ELODIN_RELEASE):
        return f"environment.sdk {obj['sdk']!r} does not match pinned {ELODIN_RELEASE}"
    if ELODIN_RELEASE not in obj["cli"]:
        return f"environment.cli {obj['cli']!r} does not match pinned {ELODIN_RELEASE}"
    if ELODIN_RELEASE not in obj["db"]:
        return f"environment.db {obj['db']!r} does not match pinned {ELODIN_RELEASE}"
    if obj["backend"] != "cranelift":
        return f"environment.backend must be 'cranelift', got {obj['backend']!r}"
    lock_sha = obj["lock_sha256"]
    if not isinstance(lock_sha, str) or not _HEX64_RE.match(lock_sha):
        return f"invalid environment.lock_sha256 {lock_sha!r}"
    return None


def _fallback_source_and_env(
    source: dict[str, Any] | None,
    environment: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved_source = source
    if resolved_source is None or _validate_source_record(resolved_source) is not None:
        resolved_source = git_source_identity(REPO_ROOT)
    resolved_env = environment
    if resolved_env is None or _validate_environment_record(resolved_env) is not None:
        try:
            resolved_env = collect_environment(REPO_ROOT, strict_pin=False)
        except Exception:
            resolved_env = {
                "python": "unknown",
                "platform": "unknown",
                "architecture": "unknown",
                "sdk": ELODIN_RELEASE,
                "cli": ELODIN_RELEASE,
                "db": ELODIN_RELEASE,
                "backend": "cranelift",
                "lock_sha256": "0" * 64,
            }
    return resolved_source, resolved_env


def build_invalid_summary(
    *,
    run_id: str,
    case_id: str,
    role: str,
    error: str,
    source: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    counts: dict[str, int] | None = None,
    files: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Construct a schema-valid margin.recovery.summary.v2 INVALID summary object."""
    resolved_source, resolved_env = _fallback_source_and_env(source, environment)
    safe_role = role if role in VALID_ROLES else "candidate"
    safe_run_id = run_id if isinstance(run_id, str) and run_id else "unknown"
    safe_case_id = case_id if isinstance(case_id, str) and case_id else "unknown"
    safe_error = str(error).strip() or "invalid run evidence"
    resolved_counts = dict(_zero_counts())
    if counts is not None:
        for key in resolved_counts:
            val = counts.get(key, 0)
            if _is_strict_int(val) and val >= 0:
                resolved_counts[key] = val
    resolved_files: dict[str, str | None] = {
        "case_sha256": None,
        "trace_sha256": None,
        "events_sha256": None,
    }
    if files is not None:
        for key in resolved_files:
            val = files.get(key)
            if isinstance(val, str) and _HEX64_RE.match(val):
                resolved_files[key] = val
    return {
        "schema": SUMMARY_SCHEMA_ID,
        "run_id": safe_run_id,
        "case_id": safe_case_id,
        "role": safe_role,
        "complete": False,
        "valid": False,
        "pass": False,
        "overall": "INVALID",
        "evidence_mode": EVIDENCE_MODE,
        "source": resolved_source,
        "environment": resolved_env,
        "counts": resolved_counts,
        "files": resolved_files,
        "requirements": None,
        "metrics": None,
        "error": safe_error,
    }


def _parse_trace_csv(trace_path: Path) -> tuple[list[tuple[Any, ...]] | None, str | None]:
    """Parse trace.csv strictly, rejecting malformed rows, bad ints, and non-finite floats."""
    try:
        with trace_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                return None, "trace.csv is empty (missing header)"
            if tuple(header) != TRACE_COLUMNS:
                return None, f"trace.csv header mismatch: got {header!r}"

            rows: list[tuple[Any, ...]] = []
            ncols = len(TRACE_COLUMNS)
            for row_num, raw in enumerate(reader):
                if len(raw) != ncols:
                    return (
                        None,
                        f"trace.csv row {row_num} has {len(raw)} columns, expected {ncols}",
                    )
                for idx in (0, 1, 20, 21):
                    if not _STRICT_INT_STR_RE.match(raw[idx]):
                        return (
                            None,
                            f"trace.csv row {row_num} column {TRACE_COLUMNS[idx]} "
                            f"is not an integer: {raw[idx]!r}",
                        )
                try:
                    step = int(raw[0])
                    t_us = int(raw[1])
                    x_m = float(raw[2])
                    y_m = float(raw[3])
                    z_m = float(raw[4])
                    vx_mps = float(raw[5])
                    vy_mps = float(raw[6])
                    vz_mps = float(raw[7])
                    qx = float(raw[8])
                    qy = float(raw[9])
                    qz = float(raw[10])
                    qw = float(raw[11])
                    wx = float(raw[12])
                    wy = float(raw[13])
                    wz = float(raw[14])
                    roll_rad = float(raw[15])
                    rotor_plus_n = float(raw[16])
                    rotor_minus_n = float(raw[17])
                    command_plus_n = float(raw[18])
                    command_minus_n = float(raw[19])
                    applied_cmd_id = int(raw[20])
                    applied_obs_id = int(raw[21])
                    clearance_m = float(raw[22])
                except ValueError as exc:
                    return None, f"trace.csv row {row_num} numeric parse error: {exc}"

                floats = (
                    x_m,
                    y_m,
                    z_m,
                    vx_mps,
                    vy_mps,
                    vz_mps,
                    qx,
                    qy,
                    qz,
                    qw,
                    wx,
                    wy,
                    wz,
                    roll_rad,
                    rotor_plus_n,
                    rotor_minus_n,
                    command_plus_n,
                    command_minus_n,
                    clearance_m,
                )
                if not all(math.isfinite(v) for v in floats):
                    return None, f"trace.csv row {row_num} contains non-finite numeric value"

                rows.append(
                    (
                        step,
                        t_us,
                        x_m,
                        y_m,
                        z_m,
                        vx_mps,
                        vy_mps,
                        vz_mps,
                        qx,
                        qy,
                        qz,
                        qw,
                        wx,
                        wy,
                        wz,
                        roll_rad,
                        rotor_plus_n,
                        rotor_minus_n,
                        command_plus_n,
                        command_minus_n,
                        applied_cmd_id,
                        applied_obs_id,
                        clearance_m,
                    )
                )
            return rows, None
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return None, f"failed reading trace.csv: {exc}"


def _parse_events_jsonl(events_path: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Parse events.jsonl strictly, rejecting NaN/Infinity and non-object lines."""
    try:
        raw_text = events_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"failed reading events.jsonl: {exc}"

    lines = raw_text.splitlines()
    if not lines:
        return None, "events.jsonl is empty"

    events: list[dict[str, Any]] = []
    for line_idx, line in enumerate(lines):
        if not line.strip():
            return None, f"events.jsonl line {line_idx} is blank"
        try:
            obj = loads_strict_json(line)
        except ValueError as exc:
            return None, f"events.jsonl line {line_idx} invalid JSON: {exc}"
        if not isinstance(obj, dict):
            return None, f"events.jsonl line {line_idx} is not a JSON object"
        events.append(obj)
    return events, None


def _available_service_between(
    start_us: int,
    end_us: int,
    pause_start_us: int,
    pause_end_us: int,
) -> int:
    """Compute exact unpaused service time in [start_us, end_us)."""
    if end_us < start_us:
        return -1
    total = end_us - start_us
    if pause_end_us <= pause_start_us:
        return total
    overlap = max(0, min(end_us, pause_end_us) - max(start_us, pause_start_us))
    return total - overlap


def _validate_summary_consistency(
    disk_summary: dict[str, Any],
    *,
    case: dict[str, Any],
    counts: dict[str, int],
    files: dict[str, str | None],
    requirements: dict[str, Any],
    metrics: dict[str, Any],
    overall: str,
) -> str | None:
    """Verify summary.json agrees with freshly recomputed hashes, counts, margins, and verdicts."""
    if disk_summary.get("run_id") != case["run_id"]:
        return (
            f"summary.json run_id {disk_summary.get('run_id')!r} != case run_id {case['run_id']!r}"
        )
    if disk_summary.get("case_id") != case["case_id"]:
        return (
            f"summary.json case_id {disk_summary.get('case_id')!r} != "
            f"case case_id {case['case_id']!r}"
        )
    if disk_summary.get("role") != case["role"]:
        return f"summary.json role {disk_summary.get('role')!r} != case role {case['role']!r}"

    disk_files = disk_summary.get("files")
    if not isinstance(disk_files, dict) or set(disk_files.keys()) != {
        "case_sha256",
        "trace_sha256",
        "events_sha256",
    }:
        return "summary.json files section missing required SHA-256 keys"
    for key, actual_hash in files.items():
        recorded = disk_files.get(key)
        if not isinstance(recorded, str) or not _HEX64_RE.match(recorded):
            return f"summary.json files.{key} is missing or malformed"
        if recorded != actual_hash:
            return f"SHA-256 mismatch for {key}: recorded {recorded}, actual {actual_hash}"

    if disk_summary.get("counts") != counts:
        return f"summary.json counts mismatch: recorded {disk_summary.get('counts')}, actual {counts}"

    if disk_summary.get("overall") != overall:
        return f"summary.json overall {disk_summary.get('overall')!r} != recomputed {overall!r}"

    expected_pass = overall == "PASS"
    if disk_summary.get("pass") is not expected_pass:
        return f"summary.json pass {disk_summary.get('pass')!r} != recomputed {expected_pass!r}"

    disk_reqs = disk_summary.get("requirements")
    if not isinstance(disk_reqs, dict) or set(disk_reqs.keys()) != set(requirements.keys()):
        return "summary.json requirements keys mismatch"
    for name, expected_req in requirements.items():
        rec_req = disk_reqs[name]
        if not isinstance(rec_req, dict) or set(rec_req.keys()) != {
            "value",
            "unit",
            "guard",
            "verdict",
        }:
            return f"summary.json requirements.{name} structure mismatch"
        if rec_req["unit"] != expected_req["unit"] or rec_req["verdict"] != expected_req["verdict"]:
            return f"summary.json requirements.{name} unit/verdict mismatch"
        if not _is_finite_number(rec_req["value"]) or not _is_finite_number(rec_req["guard"]):
            return f"summary.json requirements.{name} non-finite numeric field"
        if (
            abs(float(rec_req["value"]) - float(expected_req["value"])) > SUMMARY_FLOAT_TOL
            or abs(float(rec_req["guard"]) - float(expected_req["guard"])) > SUMMARY_FLOAT_TOL
        ):
            return f"summary.json requirements.{name} disagrees with recomputed value"

    disk_metrics = disk_summary.get("metrics")
    if not isinstance(disk_metrics, dict) or set(disk_metrics.keys()) != set(metrics.keys()):
        return "summary.json metrics keys mismatch"
    for key, expected_val in metrics.items():
        rec_val = disk_metrics[key]
        if expected_val is None:
            if rec_val is not None:
                return f"summary.json metrics.{key} expected null, got {rec_val!r}"
        elif isinstance(expected_val, bool):
            if rec_val is not expected_val:
                return f"summary.json metrics.{key} mismatch: {rec_val!r} != {expected_val!r}"
        elif isinstance(expected_val, int):
            if not _is_strict_int(rec_val) or rec_val != expected_val:
                return f"summary.json metrics.{key} mismatch: {rec_val!r} != {expected_val!r}"
        else:
            if not _is_finite_number(rec_val):
                return f"summary.json metrics.{key} non-finite"
            if abs(float(rec_val) - float(expected_val)) > SUMMARY_FLOAT_TOL:
                return f"summary.json metrics.{key} disagrees with recomputed value"

    if disk_summary.get("error") is not None:
        return f"summary.json valid=true but error is non-null: {disk_summary.get('error')!r}"
    return None


def validate_and_score_run_dir(
    run_root: Path,
    *,
    check_hashes: bool = True,
    source: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Authoritatively validate margin/{case.json,trace.csv,events.jsonl[,summary.json]} and score.

    Returns a schema-conformant margin.recovery.summary.v2 dictionary.
    Finite physical violations remain valid=True, overall='FAIL', pass=False.
    Any structural, hash, NaN, symmetry, quaternion, service-accounting, capture-ownership,
    or lineage violation produces complete=False, valid=False, pass=False, overall='INVALID'.
    """
    run_root = Path(run_root)
    margin_dir = run_root / "margin"
    case_path = margin_dir / "case.json"
    trace_path = margin_dir / "trace.csv"
    events_path = margin_dir / "events.jsonl"
    summary_path = margin_dir / "summary.json"

    actual_files: dict[str, str | None] = {
        "case_sha256": _safe_sha256(case_path),
        "trace_sha256": _safe_sha256(trace_path),
        "events_sha256": _safe_sha256(events_path),
    }

    run_id_hint = run_root.name or "unknown"
    case_id_hint = "unknown"
    role_hint = "candidate"
    resolved_source = source
    resolved_env = environment

    def _invalid(err: str, counts: dict[str, int] | None = None) -> dict[str, Any]:
        return build_invalid_summary(
            run_id=run_id_hint,
            case_id=case_id_hint,
            role=role_hint,
            error=err,
            source=resolved_source,
            environment=resolved_env,
            counts=counts,
            files=actual_files,
        )

    # 1. Inspect summary.json when present (or required when check_hashes=True)
    disk_summary: dict[str, Any] | None = None
    if summary_path.is_file():
        try:
            parsed_summary = load_strict_json(summary_path)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            return _invalid(f"invalid margin/summary.json: {exc}")
        if not isinstance(parsed_summary, dict):
            return _invalid("margin/summary.json must be a JSON object")
        disk_summary = parsed_summary

        if isinstance(disk_summary.get("run_id"), str) and disk_summary["run_id"]:
            run_id_hint = disk_summary["run_id"]
        if isinstance(disk_summary.get("case_id"), str) and disk_summary["case_id"]:
            case_id_hint = disk_summary["case_id"]
        if disk_summary.get("role") in VALID_ROLES:
            role_hint = disk_summary["role"]

        if resolved_source is None and isinstance(disk_summary.get("source"), dict):
            resolved_source = disk_summary["source"]
        if resolved_env is None and isinstance(disk_summary.get("environment"), dict):
            resolved_env = disk_summary["environment"]

        if check_hashes:
            if disk_summary.get("schema") != SUMMARY_SCHEMA_ID:
                return _invalid(
                    f"summary.json schema mismatch: {disk_summary.get('schema')!r}",
                    counts=disk_summary.get("counts") if isinstance(disk_summary.get("counts"), dict) else None,
                )
            if disk_summary.get("evidence_mode") != EVIDENCE_MODE:
                return _invalid(
                    f"summary.json evidence_mode mismatch: {disk_summary.get('evidence_mode')!r}",
                    counts=disk_summary.get("counts") if isinstance(disk_summary.get("counts"), dict) else None,
                )
            src_err = _validate_source_record(disk_summary.get("source"))
            if src_err is not None:
                return _invalid(f"summary.json {src_err}")
            env_err = _validate_environment_record(disk_summary.get("environment"))
            if env_err is not None:
                return _invalid(f"summary.json {env_err}")

            # If summary already recorded an incomplete/invalid execution, never promote it
            if disk_summary.get("complete") is not True or disk_summary.get("valid") is not True:
                recorded_err = disk_summary.get("error")
                err_msg = (
                    str(recorded_err)
                    if isinstance(recorded_err, str) and recorded_err.strip()
                    else "summary.json marks run incomplete or invalid"
                )
                return _invalid(
                    err_msg,
                    counts=disk_summary.get("counts") if isinstance(disk_summary.get("counts"), dict) else None,
                )

            # Verify raw-byte SHA-256 digests immediately before trusting file contents
            disk_files = disk_summary.get("files")
            if not isinstance(disk_files, dict) or set(disk_files.keys()) != {
                "case_sha256",
                "trace_sha256",
                "events_sha256",
            }:
                return _invalid("summary.json files object missing required SHA-256 digests")
            for key, actual_hash in actual_files.items():
                if actual_hash is None:
                    return _invalid(f"missing artifact required by summary.json ({key})")
                recorded_hash = disk_files.get(key)
                if not isinstance(recorded_hash, str) or not _HEX64_RE.match(recorded_hash):
                    return _invalid(f"malformed digest in summary.json files.{key}")
                if recorded_hash != actual_hash:
                    return _invalid(
                        f"SHA-256 digest mismatch for {key}: "
                        f"expected {recorded_hash}, observed {actual_hash}"
                    )
    elif check_hashes:
        return _invalid("missing margin/summary.json (incomplete run)")

    # Validate source & environment records
    if resolved_source is None:
        resolved_source = git_source_identity(REPO_ROOT)
    if resolved_env is None:
        try:
            resolved_env = collect_environment(REPO_ROOT, strict_pin=True)
        except Exception as exc:
            return _invalid(f"environment validation failed: {exc}")
    src_err = _validate_source_record(resolved_source)
    if src_err is not None:
        return _invalid(src_err)
    env_err = _validate_environment_record(resolved_env)
    if env_err is not None:
        return _invalid(env_err)

    # 2. Load & validate case.json
    if not case_path.is_file():
        return _invalid("missing margin/case.json")
    try:
        case = load_strict_json(case_path)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return _invalid(f"invalid margin/case.json: {exc}")
    if isinstance(case, dict):
        if isinstance(case.get("run_id"), str) and case["run_id"]:
            run_id_hint = case["run_id"]
        if isinstance(case.get("case_id"), str) and case["case_id"]:
            case_id_hint = case["case_id"]
        if case.get("role") in VALID_ROLES:
            role_hint = case["role"]
    try:
        validate_case_dict(case)
    except CaseValidationError as exc:
        return _invalid(f"case validation failed: {exc}")

    dt_us = int(case["physics_dt_us"])
    policy = str(case["policy"])
    onset_us = int(case["onset_us"])
    duration_us = int(case["duration_us"])
    pause_start_us = onset_us
    pause_end_us = onset_us + duration_us if duration_us > 0 else onset_us

    def _is_paused(t_val: int) -> bool:
        return duration_us > 0 and pause_start_us <= t_val < pause_end_us

    # 3. Load & parse trace.csv
    if not trace_path.is_file():
        return _invalid("missing margin/trace.csv")
    rows, trace_err = _parse_trace_csv(trace_path)
    if trace_err is not None or rows is None:
        return _invalid(trace_err or "failed to parse trace.csv")

    expected_steps = HORIZON_US // dt_us
    expected_rows = expected_steps + 1
    if len(rows) != expected_rows:
        return _invalid(
            f"expected {expected_rows} canonical state rows, observed {len(rows)}",
            counts={**_zero_counts(), "state_rows": len(rows)},
        )

    # Quick canonical step/time check so trace_by_step indexing by t_us // dt_us is authoritative
    for idx, row in enumerate(rows):
        if row[0] != idx or row[1] != idx * dt_us:
            return _invalid(
                f"canonical step/t_us mismatch at row {idx}: step={row[0]}, t_us={row[1]}",
                counts={**_zero_counts(), "state_rows": len(rows)},
            )

    # 4. Load, parse, and exhaustively validate events.jsonl
    if not events_path.is_file():
        return _invalid(
            "missing margin/events.jsonl",
            counts={**_zero_counts(), "state_rows": len(rows)},
        )
    events, events_err = _parse_events_jsonl(events_path)
    if events_err is not None or events is None:
        return _invalid(
            events_err or "failed to parse events.jsonl",
            counts={**_zero_counts(), "state_rows": len(rows)},
        )

    expected_captures = HORIZON_US // OBSERVATION_PERIOD_US
    expected_guidance = HORIZON_US // GUIDANCE_PERIOD_US
    expected_commands = HORIZON_US // ATTITUDE_PERIOD_US

    counts = _zero_counts()
    counts["state_rows"] = len(rows)

    prev_t_us = 0
    prev_rank_at_t = -1
    next_capture_id = 0
    next_guidance_id = 0
    next_command_id = 0

    capture_t_by_id: dict[int, int] = {-1: 0}
    replaced_obs_ids: set[int] = set()
    started_obs_ids: set[int] = set()
    ready_obs_ids: set[int] = set()
    known_completed_obs: set[int] = {-1}
    latest_completed_obs = -1

    waiting: deque[int] = deque()
    awaiting_replace: tuple[int, int, int] | None = None  # (expected_t_us, old_obs_id, new_obs_id)
    active_job: tuple[int, int] | None = None  # (obs_id, start_t_us)

    latest_guidance_id: int | None = None
    latest_guidance_obs: int | None = None
    command_events_by_id: dict[int, dict[str, Any]] = {}

    max_guidance_age_us = 0
    saturation_observed = False

    for seq_idx, ev in enumerate(events):
        ev_seq = ev.get("event_seq")
        if not _is_strict_int(ev_seq) or ev_seq != seq_idx:
            return _invalid(
                f"non-consecutive event_seq {ev_seq!r} at index {seq_idx}",
                counts=counts,
            )
        t_ev = ev.get("t_us")
        if not _is_strict_int(t_ev) or t_ev < 0 or t_ev > HORIZON_US or t_ev % dt_us != 0:
            return _invalid(
                f"invalid event t_us {t_ev!r} at event_seq {seq_idx}",
                counts=counts,
            )
        if t_ev < prev_t_us:
            return _invalid(
                f"non-monotonic event t_us {t_ev} < {prev_t_us} at event_seq {seq_idx}",
                counts=counts,
            )

        kind = ev.get("kind")
        if not isinstance(kind, str) or kind not in _EVENT_KEYS_BY_KIND:
            return _invalid(f"unknown event kind {kind!r} at event_seq {seq_idx}", counts=counts)
        if frozenset(ev.keys()) != _EVENT_KEYS_BY_KIND[kind]:
            return _invalid(
                f"event_seq {seq_idx} ({kind}) keys mismatch: got {sorted(ev.keys())}",
                counts=counts,
            )

        rank = _EVENT_KIND_RANK[kind]
        if t_ev == prev_t_us:
            if rank <= prev_rank_at_t:
                return _invalid(
                    f"out-of-order intra-tick event {kind!r} at t_us={t_ev}, event_seq={seq_idx}",
                    counts=counts,
                )
        else:
            if awaiting_replace is not None:
                return _invalid(
                    f"missing replace event for latest-pending overwrite at t_us={awaiting_replace[0]}",
                    counts=counts,
                )
            if (
                prev_t_us < HORIZON_US
                and active_job is None
                and len(waiting) > 0
                and not _is_paused(prev_t_us)
            ):
                return _invalid(
                    f"worker remained idle with waiting job(s) {list(waiting)} while unpaused at t_us={prev_t_us}",
                    counts=counts,
                )
            prev_t_us = t_ev
        prev_rank_at_t = rank

        if awaiting_replace is not None and kind != "replace":
            return _invalid(
                f"expected replace event immediately after latest-pending capture at t_us={awaiting_replace[0]}, "
                f"got {kind!r} at event_seq={seq_idx}",
                counts=counts,
            )

        if kind == "capture":
            obs_id = ev["observation_id"]
            if (
                not _is_strict_int(obs_id)
                or obs_id != next_capture_id
                or obs_id < 0
                or obs_id >= expected_captures
            ):
                return _invalid(
                    f"invalid capture observation_id {obs_id!r} (expected {next_capture_id}) "
                    f"at event_seq {seq_idx}",
                    counts=counts,
                )
            if t_ev != obs_id * OBSERVATION_PERIOD_US or t_ev >= HORIZON_US:
                return _invalid(
                    f"capture {obs_id} at off-grid t_us={t_ev} (expected {obs_id * OBSERVATION_PERIOD_US})",
                    counts=counts,
                )
            pos_m = ev["position_m"]
            vel_mps = ev["velocity_mps"]
            if (
                not isinstance(pos_m, list)
                or len(pos_m) != 2
                or not all(_is_finite_number(v) for v in pos_m)
                or not isinstance(vel_mps, list)
                or len(vel_mps) != 2
                or not all(_is_finite_number(v) for v in vel_mps)
            ):
                return _invalid(
                    f"capture {obs_id} has invalid position_m/velocity_mps payload",
                    counts=counts,
                )

            # Capture payload ownership: MUST match this branch's own canonical trace row at t_ev!
            trace_row = rows[t_ev // dt_us]
            row_y, row_z = trace_row[3], trace_row[4]
            row_vy, row_vz = trace_row[6], trace_row[7]
            if (
                abs(float(pos_m[0]) - row_y) > CAPTURE_PAYLOAD_TOL
                or abs(float(pos_m[1]) - row_z) > CAPTURE_PAYLOAD_TOL
                or abs(float(vel_mps[0]) - row_vy) > CAPTURE_PAYLOAD_TOL
                or abs(float(vel_mps[1]) - row_vz) > CAPTURE_PAYLOAD_TOL
            ):
                return _invalid(
                    f"capture {obs_id} at t_us={t_ev} payload does not match branch trace state "
                    f"(capture pos={pos_m}, vel={vel_mps}; trace y={row_y}, z={row_z}, vy={row_vy}, vz={row_vz})",
                    counts=counts,
                )

            capture_t_by_id[obs_id] = t_ev
            next_capture_id += 1
            counts["captures"] += 1

            if policy == "latest":
                if waiting:
                    awaiting_replace = (t_ev, waiting[0], obs_id)
                else:
                    waiting.append(obs_id)
            else:
                if len(waiting) >= FIFO_CAPACITY:
                    return _invalid(
                        f"FIFO waiting queue overflow at capture {obs_id} (capacity={FIFO_CAPACITY})",
                        counts=counts,
                    )
                waiting.append(obs_id)

        elif kind == "replace":
            if policy != "latest":
                return _invalid(
                    f"replace event is invalid under policy {policy!r} at event_seq {seq_idx}",
                    counts=counts,
                )
            old_id = ev["old_observation_id"]
            new_id = ev["new_observation_id"]
            if not (_is_strict_int(old_id) and _is_strict_int(new_id)):
                return _invalid(
                    f"replace event has non-integer IDs at event_seq {seq_idx}",
                    counts=counts,
                )
            if awaiting_replace is None:
                return _invalid(
                    f"unexpected replace event at t_us={t_ev}, event_seq={seq_idx}",
                    counts=counts,
                )
            exp_t, exp_old, exp_new = awaiting_replace
            if t_ev != exp_t or old_id != exp_old or new_id != exp_new:
                return _invalid(
                    f"replace event mismatch at event_seq={seq_idx}: got ({old_id}->{new_id} at {t_ev}), "
                    f"expected ({exp_old}->{exp_new} at {exp_t})",
                    counts=counts,
                )
            if active_job is not None and active_job[0] == old_id:
                return _invalid(
                    f"replace event attempted to replace active job {old_id}",
                    counts=counts,
                )
            waiting.popleft()
            waiting.append(new_id)
            replaced_obs_ids.add(old_id)
            awaiting_replace = None
            counts["replacements"] += 1

        elif kind == "start":
            obs_id = ev["observation_id"]
            req_svc = ev["required_service_us"]
            if not _is_strict_int(obs_id) or not _is_strict_int(req_svc):
                return _invalid(f"start event has non-integer fields at event_seq {seq_idx}", counts=counts)
            if req_svc != SERVICE_US:
                return _invalid(
                    f"start event required_service_us={req_svc} != {SERVICE_US} at event_seq {seq_idx}",
                    counts=counts,
                )
            if t_ev >= HORIZON_US:
                return _invalid(f"start event at horizon t_us={t_ev} is forbidden", counts=counts)
            if _is_paused(t_ev):
                return _invalid(
                    f"start event for obs {obs_id} during pause [{pause_start_us},{pause_end_us}) at t_us={t_ev}",
                    counts=counts,
                )
            if active_job is not None:
                return _invalid(
                    f"start event for obs {obs_id} while worker is busy with obs {active_job[0]}",
                    counts=counts,
                )
            if obs_id in replaced_obs_ids:
                return _invalid(f"replaced obs {obs_id} started at t_us={t_ev}", counts=counts)
            if obs_id not in capture_t_by_id or obs_id < 0:
                return _invalid(f"start event references unknown obs {obs_id}", counts=counts)
            if obs_id in started_obs_ids:
                return _invalid(f"duplicate start event for obs {obs_id}", counts=counts)
            if not waiting or waiting[0] != obs_id:
                return _invalid(
                    f"start event dispatched obs {obs_id}, expected waiting head "
                    f"{waiting[0] if waiting else None} at t_us={t_ev}",
                    counts=counts,
                )
            waiting.popleft()
            started_obs_ids.add(obs_id)
            active_job = (obs_id, t_ev)
            counts["starts"] += 1

        elif kind == "ready":
            obs_id = ev["observation_id"]
            if not _is_strict_int(obs_id):
                return _invalid(f"ready event has non-integer observation_id at event_seq {seq_idx}", counts=counts)
            if obs_id in replaced_obs_ids:
                return _invalid(f"replaced obs {obs_id} became ready at t_us={t_ev}", counts=counts)
            if active_job is None:
                return _invalid(f"ready event for obs {obs_id} with no active job at t_us={t_ev}", counts=counts)
            active_obs_id, start_t_us = active_job
            if obs_id != active_obs_id:
                return _invalid(
                    f"ready event for obs {obs_id} does not match active job {active_obs_id}",
                    counts=counts,
                )
            if t_ev <= start_t_us:
                return _invalid(
                    f"ready event for obs {obs_id} at t_us={t_ev} did not strictly follow start {start_t_us}",
                    counts=counts,
                )
            if _is_paused(t_ev - dt_us):
                return _invalid(
                    f"ready event for obs {obs_id} at t_us={t_ev} completed during paused interval",
                    counts=counts,
                )
            avail_us = _available_service_between(start_t_us, t_ev, pause_start_us, pause_end_us)
            if avail_us != SERVICE_US:
                return _invalid(
                    f"invalid service accounting for obs {obs_id}: start={start_t_us}, "
                    f"ready={t_ev}, unpaused_service={avail_us} us != {SERVICE_US} us",
                    counts=counts,
                )
            if obs_id <= latest_completed_obs:
                return _invalid(
                    f"ready observation_id {obs_id} is not strictly greater than "
                    f"previous completed {latest_completed_obs}",
                    counts=counts,
                )
            active_job = None
            ready_obs_ids.add(obs_id)
            known_completed_obs.add(obs_id)
            latest_completed_obs = obs_id
            counts["completions"] += 1

        elif kind == "guidance":
            g_id = ev["guidance_id"]
            obs_id = ev["observation_id"]
            if not (_is_strict_int(g_id) and _is_strict_int(obs_id)):
                return _invalid(f"guidance event has non-integer IDs at event_seq {seq_idx}", counts=counts)
            if g_id != next_guidance_id or g_id < 0 or g_id >= expected_guidance:
                return _invalid(
                    f"invalid guidance_id {g_id} (expected {next_guidance_id}) at event_seq {seq_idx}",
                    counts=counts,
                )
            if t_ev != g_id * GUIDANCE_PERIOD_US or t_ev >= HORIZON_US:
                return _invalid(
                    f"guidance {g_id} at off-grid t_us={t_ev} (expected {g_id * GUIDANCE_PERIOD_US})",
                    counts=counts,
                )
            if not (
                _is_finite_number(ev["desired_roll_rad"])
                and _is_finite_number(ev["desired_total_thrust_n"])
            ):
                return _invalid(f"guidance {g_id} has non-finite target values", counts=counts)
            if obs_id in replaced_obs_ids:
                return _invalid(f"guidance {g_id} consumed replaced obs {obs_id}", counts=counts)
            if obs_id not in known_completed_obs or obs_id != latest_completed_obs:
                return _invalid(
                    f"guidance {g_id} consumed observation_id {obs_id}, "
                    f"expected latest completed {latest_completed_obs}",
                    counts=counts,
                )
            cap_t = capture_t_by_id[obs_id]
            age_us = t_ev - cap_t
            if age_us < 0:
                return _invalid(
                    f"guidance {g_id} at t_us={t_ev} consumed future capture obs {obs_id} (t={cap_t})",
                    counts=counts,
                )
            if age_us > max_guidance_age_us:
                max_guidance_age_us = age_us
            latest_guidance_id = g_id
            latest_guidance_obs = obs_id
            next_guidance_id += 1
            counts["guidance_calls"] += 1

        elif kind == "command":
            cmd_id = ev["command_id"]
            g_id = ev["guidance_id"]
            obs_id = ev["observation_id"]
            if not (_is_strict_int(cmd_id) and _is_strict_int(g_id) and _is_strict_int(obs_id)):
                return _invalid(f"command event has non-integer IDs at event_seq {seq_idx}", counts=counts)
            if cmd_id != next_command_id or cmd_id < 0 or cmd_id >= expected_commands:
                return _invalid(
                    f"invalid command_id {cmd_id} (expected {next_command_id}) at event_seq {seq_idx}",
                    counts=counts,
                )
            if t_ev != cmd_id * ATTITUDE_PERIOD_US or t_ev >= HORIZON_US:
                return _invalid(
                    f"command {cmd_id} at off-grid t_us={t_ev} (expected {cmd_id * ATTITUDE_PERIOD_US})",
                    counts=counts,
                )
            if not (
                _is_finite_number(ev["command_plus_n"])
                and _is_finite_number(ev["command_minus_n"])
            ):
                return _invalid(f"command {cmd_id} has non-finite command values", counts=counts)
            if not isinstance(ev["saturated"], bool):
                return _invalid(f"command {cmd_id} saturated field must be bool", counts=counts)
            if latest_guidance_id is None or g_id != latest_guidance_id:
                return _invalid(
                    f"command {cmd_id} references guidance_id {g_id}, "
                    f"expected latest guidance {latest_guidance_id}",
                    counts=counts,
                )
            if obs_id in replaced_obs_ids:
                return _invalid(f"command {cmd_id} references replaced obs {obs_id}", counts=counts)
            if obs_id not in known_completed_obs or obs_id != latest_guidance_obs:
                return _invalid(
                    f"command {cmd_id} references observation_id {obs_id}, "
                    f"expected guidance observation {latest_guidance_obs}",
                    counts=counts,
                )
            if ev["saturated"]:
                saturation_observed = True
            command_events_by_id[cmd_id] = ev
            next_command_id += 1
            counts["attitude_commands"] += 1

    if awaiting_replace is not None:
        return _invalid("unterminated latest-pending capture without replace event", counts=counts)
    if active_job is not None or len(waiting) > 0:
        return _invalid(
            f"unfinished worker jobs at horizon: active={active_job}, waiting={list(waiting)}",
            counts=counts,
        )
    if counts["captures"] != expected_captures:
        return _invalid(
            f"expected {expected_captures} captures, observed {counts['captures']}",
            counts=counts,
        )
    if counts["guidance_calls"] != expected_guidance:
        return _invalid(
            f"expected {expected_guidance} guidance calls, observed {counts['guidance_calls']}",
            counts=counts,
        )
    if counts["attitude_commands"] != expected_commands:
        return _invalid(
            f"expected {expected_commands} attitude commands, observed {counts['attitude_commands']}",
            counts=counts,
        )
    if counts["starts"] != counts["completions"]:
        return _invalid(
            f"starts ({counts['starts']}) != completions ({counts['completions']})",
            counts=counts,
        )
    if policy == "fifo":
        if counts["replacements"] != 0 or counts["starts"] != expected_captures:
            return _invalid(
                f"fifo counts mismatch: starts={counts['starts']}, replacements={counts['replacements']}",
                counts=counts,
            )
    else:
        if counts["starts"] + counts["replacements"] != expected_captures:
            return _invalid(
                f"latest counts mismatch: starts={counts['starts']} + "
                f"replacements={counts['replacements']} != {expected_captures}",
                counts=counts,
            )

    # 5. Validate every canonical trace row & compute authoritative extrema/margins
    min_clearance = math.inf
    clearance_min_t_us = 0
    first_clearance_crossing_us: int | None = None
    max_abs_y = 0.0
    min_z = math.inf
    max_z = -math.inf
    max_abs_roll = 0.0
    recovery_pos_max = 0.0
    recovery_speed_max = 0.0
    recovery_samples = 0

    for idx, row in enumerate(rows):
        (
            _step,
            t_us,
            x_m,
            y_m,
            z_m,
            vx_mps,
            vy_mps,
            vz_mps,
            qx,
            qy,
            qz,
            qw,
            _wx,
            wy,
            wz,
            roll_rad,
            rotor_plus_n,
            rotor_minus_n,
            command_plus_n,
            command_minus_n,
            applied_cmd_id,
            applied_obs_id,
            clearance_m,
        ) = row

        # Planar symmetry & unit quaternion invariants
        off_axis_max = max(abs(x_m), abs(vx_mps), abs(qy), abs(qz), abs(wy), abs(wz))
        if off_axis_max > PLANAR_INVARIANT_TOL:
            return _invalid(
                f"planar symmetry invariant violated at step {idx} (t_us={t_us}): "
                f"max off-axis={off_axis_max:.3e} > {PLANAR_INVARIANT_TOL:.1e}",
                counts=counts,
            )

        q_norm_err = abs(math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) - 1.0)
        if q_norm_err > QUATERNION_NORM_TOL:
            return _invalid(
                f"quaternion norm error at step {idx} (t_us={t_us}): "
                f"|norm(q)-1|={q_norm_err:.3e} > {QUATERNION_NORM_TOL:.1e}",
                counts=counts,
            )

        expected_roll = 2.0 * math.atan2(qx, qw)
        if abs(roll_rad - expected_roll) > ROLL_DERIVED_TOL:
            return _invalid(
                f"roll_rad mismatch at step {idx} (t_us={t_us}): "
                f"recorded={roll_rad}, derived={expected_roll}",
                counts=counts,
            )

        abs_y = abs(y_m)
        calc_clearance = BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M - abs_y
        if abs(clearance_m - calc_clearance) > CLEARANCE_CONSISTENCY_TOL:
            return _invalid(
                f"clearance_m mismatch at step {idx} (t_us={t_us}): "
                f"recorded={clearance_m}, 0.57-|y|={calc_clearance}",
                counts=counts,
            )

        # Ending-interval command & source lineage validation
        if idx == 0:
            if applied_cmd_id != -1 or applied_obs_id != -1:
                return _invalid(
                    f"row 0 must have applied IDs (-1, -1), got ({applied_cmd_id}, {applied_obs_id})",
                    counts=counts,
                )
            if (
                abs(rotor_plus_n - HOVER_ROTOR_THRUST_N) > COMMAND_CONSISTENCY_TOL
                or abs(rotor_minus_n - HOVER_ROTOR_THRUST_N) > COMMAND_CONSISTENCY_TOL
                or abs(command_plus_n - HOVER_ROTOR_THRUST_N) > COMMAND_CONSISTENCY_TOL
                or abs(command_minus_n - HOVER_ROTOR_THRUST_N) > COMMAND_CONSISTENCY_TOL
            ):
                return _invalid(
                    "row 0 motor/command initialization does not match hover thrust",
                    counts=counts,
                )
        else:
            expected_cmd_id = ((idx - 1) * dt_us) // ATTITUDE_PERIOD_US
            if applied_cmd_id != expected_cmd_id:
                return _invalid(
                    f"row {idx} ending interval [{(idx - 1) * dt_us},{idx * dt_us}) applied "
                    f"command_id {applied_cmd_id}, expected {expected_cmd_id}",
                    counts=counts,
                )
            cmd_ev = command_events_by_id.get(applied_cmd_id)
            if cmd_ev is None:
                return _invalid(
                    f"row {idx} references unknown applied_command_id {applied_cmd_id}",
                    counts=counts,
                )
            if applied_obs_id in replaced_obs_ids or applied_obs_id not in known_completed_obs:
                return _invalid(
                    f"row {idx} references unknown or replaced applied_observation_id {applied_obs_id}",
                    counts=counts,
                )
            if applied_obs_id != int(cmd_ev["observation_id"]):
                return _invalid(
                    f"row {idx} applied_observation_id {applied_obs_id} disagrees with "
                    f"command {applied_cmd_id} ({cmd_ev['observation_id']})",
                    counts=counts,
                )
            if (
                abs(command_plus_n - float(cmd_ev["command_plus_n"])) > COMMAND_CONSISTENCY_TOL
                or abs(command_minus_n - float(cmd_ev["command_minus_n"])) > COMMAND_CONSISTENCY_TOL
            ):
                return _invalid(
                    f"row {idx} held commands disagree with command event {applied_cmd_id}",
                    counts=counts,
                )

        # Authoritative extrema from physical state (strict '<' for stable earliest tie rule)
        if abs_y > max_abs_y:
            max_abs_y = abs_y
        if calc_clearance < min_clearance:
            min_clearance = calc_clearance
            clearance_min_t_us = t_us
        if first_clearance_crossing_us is None and calc_clearance < 0.0:
            first_clearance_crossing_us = t_us

        if z_m < min_z:
            min_z = z_m
        if z_m > max_z:
            max_z = z_m

        abs_roll = abs(roll_rad)
        if abs_roll > max_abs_roll:
            max_abs_roll = abs_roll

        if RECOVERY_START_US <= t_us <= HORIZON_US:
            recovery_samples += 1
            r_pos = math.hypot(y_m, z_m - 2.0)
            r_spd = math.hypot(vy_mps, vz_mps)
            if r_pos > recovery_pos_max:
                recovery_pos_max = r_pos
            if r_spd > recovery_speed_max:
                recovery_speed_max = r_spd

    if recovery_samples == 0:
        return _invalid("no samples found in closed recovery window [10s, 12s]", counts=counts)

    # 6. Compute the 5 requirement margins, guards, verdicts, and overall outcome
    clearance_val = float(min_clearance)
    altitude_val = float(min(min_z - ALTITUDE_MIN_M, ALTITUDE_MAX_M - max_z))
    tilt_val = float(TILT_LIMIT_RAD - max_abs_roll)
    rec_pos_val = float(RECOVERY_POSITION_LIMIT_M - recovery_pos_max)
    rec_spd_val = float(RECOVERY_SPEED_LIMIT_MPS - recovery_speed_max)

    requirements: dict[str, Any] = {
        "clearance": {
            "value": clearance_val,
            "unit": "m",
            "guard": POSITION_GUARD_M,
            "verdict": requirement_verdict(clearance_val, POSITION_GUARD_M),
        },
        "altitude": {
            "value": altitude_val,
            "unit": "m",
            "guard": POSITION_GUARD_M,
            "verdict": requirement_verdict(altitude_val, POSITION_GUARD_M),
        },
        "tilt": {
            "value": tilt_val,
            "unit": "rad",
            "guard": TILT_GUARD_RAD,
            "verdict": requirement_verdict(tilt_val, TILT_GUARD_RAD),
        },
        "recovery_position": {
            "value": rec_pos_val,
            "unit": "m",
            "guard": POSITION_GUARD_M,
            "verdict": requirement_verdict(rec_pos_val, POSITION_GUARD_M),
        },
        "recovery_speed": {
            "value": rec_spd_val,
            "unit": "m/s",
            "guard": SPEED_GUARD_MPS,
            "verdict": requirement_verdict(rec_spd_val, SPEED_GUARD_MPS),
        },
    }

    verdicts = [req["verdict"] for req in requirements.values()]
    if any(v == "FAIL" for v in verdicts):
        overall = "FAIL"
    elif all(v == "PASS" for v in verdicts):
        overall = "PASS"
    else:
        overall = "INCONCLUSIVE"

    metrics: dict[str, Any] = {
        "clearance_m": clearance_val,
        "clearance_min_t_us": int(clearance_min_t_us),
        "first_clearance_crossing_us": (
            int(first_clearance_crossing_us) if first_clearance_crossing_us is not None else None
        ),
        "max_guidance_age_us": int(max_guidance_age_us),
        "max_abs_y_m": float(max_abs_y),
        "min_z_m": float(min_z),
        "max_z_m": float(max_z),
        "max_abs_roll_rad": float(max_abs_roll),
        "recovery_position_max_m": float(recovery_pos_max),
        "recovery_speed_max_mps": float(recovery_speed_max),
        "saturation_observed": bool(saturation_observed),
    }

    # 7. When validating against an existing summary.json, ensure no tampered fields exist
    if check_hashes and disk_summary is not None:
        consistency_err = _validate_summary_consistency(
            disk_summary,
            case=case,
            counts=counts,
            files=actual_files,
            requirements=requirements,
            metrics=metrics,
            overall=overall,
        )
        if consistency_err is not None:
            return _invalid(consistency_err, counts=counts)

    return {
        "schema": SUMMARY_SCHEMA_ID,
        "run_id": case["run_id"],
        "case_id": case["case_id"],
        "role": case["role"],
        "complete": True,
        "valid": True,
        "pass": overall == "PASS",
        "overall": overall,
        "evidence_mode": EVIDENCE_MODE,
        "source": resolved_source,
        "environment": resolved_env,
        "counts": counts,
        "files": actual_files,
        "requirements": requirements,
        "metrics": metrics,
        "error": None,
    }


def _case_compatibility_payload(case: dict[str, Any]) -> dict[str, Any]:
    """Extract every case field excluding run_id, role, and policy."""
    return {k: v for k, v in case.items() if k not in ("run_id", "role", "policy")}


def _try_load_case(run_root: Path) -> dict[str, Any] | None:
    case_path = run_root / "margin" / "case.json"
    if not case_path.is_file():
        return None
    try:
        obj = load_strict_json(case_path)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def classify_pair(ref_root: Path, cand_root: Path) -> dict[str, Any]:
    """Validate and classify a paired (reference/nominal vs candidate) evaluation per Section 6."""
    ref_root = Path(ref_root)
    cand_root = Path(cand_root)

    ref_summary = validate_and_score_run_dir(ref_root, check_hashes=True)
    cand_summary = validate_and_score_run_dir(cand_root, check_hashes=True)

    ref_case = _try_load_case(ref_root)
    cand_case = _try_load_case(cand_root)

    case_id = (
        ref_case.get("case_id")
        if isinstance(ref_case, dict) and isinstance(ref_case.get("case_id"), str)
        else ref_summary.get("case_id", "unknown")
    )
    duration_us = (
        int(ref_case["duration_us"])
        if isinstance(ref_case, dict) and _is_strict_int(ref_case.get("duration_us"))
        else None
    )
    physics_dt_us = (
        int(ref_case["physics_dt_us"])
        if isinstance(ref_case, dict) and _is_strict_int(ref_case.get("physics_dt_us"))
        else None
    )

    # Compatibility checks first whenever both case.json files exist (Fields_and_Events.txt Sec 6)
    if ref_case is not None and cand_case is not None:
        incompat_reason: str | None = None
        if _case_compatibility_payload(ref_case) != _case_compatibility_payload(cand_case):
            incompat_reason = "case physical/fault/numerics settings differ between reference and candidate"
        elif ref_case.get("run_id") == cand_case.get("run_id"):
            incompat_reason = f"pair shares identical run_id {ref_case.get('run_id')!r}"
        elif ref_case.get("role") not in ("reference", "nominal") or ref_case.get("policy") != "latest":
            incompat_reason = (
                f"invalid reference role/policy: role={ref_case.get('role')!r}, "
                f"policy={ref_case.get('policy')!r}"
            )
        elif cand_case.get("role") != "candidate" or cand_case.get("policy") != "fifo":
            incompat_reason = (
                f"invalid candidate role/policy: role={cand_case.get('role')!r}, "
                f"policy={cand_case.get('policy')!r}"
            )
        elif ref_summary["source"] != cand_summary["source"]:
            incompat_reason = "source revision mismatch between reference and candidate"
        elif ref_summary["environment"] != cand_summary["environment"]:
            incompat_reason = "environment identity mismatch between reference and candidate"

        if incompat_reason is not None:
            return {
                "classification": "INCOMPARABLE",
                "compatible": False,
                "valid": False,
                "reason": incompat_reason,
                "case_id": case_id,
                "duration_us": duration_us,
                "physics_dt_us": physics_dt_us,
                "reference": ref_summary,
                "candidate": cand_summary,
            }

    # Missing or invalid branch -> INVALID
    if not (ref_summary["complete"] and ref_summary["valid"]):
        return {
            "classification": "INVALID",
            "compatible": ref_case is not None and cand_case is not None,
            "valid": False,
            "reason": f"reference invalid: {ref_summary['error']}",
            "case_id": case_id,
            "duration_us": duration_us,
            "physics_dt_us": physics_dt_us,
            "reference": ref_summary,
            "candidate": cand_summary,
        }
    if not (cand_summary["complete"] and cand_summary["valid"]):
        return {
            "classification": "INVALID",
            "compatible": ref_case is not None and cand_case is not None,
            "valid": False,
            "reason": f"candidate invalid: {cand_summary['error']}",
            "case_id": case_id,
            "duration_us": duration_us,
            "physics_dt_us": physics_dt_us,
            "reference": ref_summary,
            "candidate": cand_summary,
        }

    # Exact 8-label classification table (Fields_and_Events.txt Sec 6)
    ref_overall = ref_summary["overall"]
    cand_overall = cand_summary["overall"]
    cand_clearance = cand_summary["requirements"]["clearance"]["verdict"]

    if ref_overall == "PASS" and cand_clearance == "FAIL":
        classification = "CLEARANCE_REGRESSION"
    elif ref_overall == "PASS" and cand_clearance == "PASS" and cand_overall == "FAIL":
        classification = "OTHER_REGRESSION"
    elif ref_overall == "PASS" and cand_overall == "PASS":
        classification = "BOTH_PASS"
    elif ref_overall == "FAIL" and cand_overall == "FAIL":
        classification = "BOTH_FAIL"
    elif ref_overall == "FAIL" and cand_overall == "PASS":
        classification = "REFERENCE_ONLY_FAIL"
    else:
        classification = "INCONCLUSIVE"

    return {
        "classification": classification,
        "compatible": True,
        "valid": True,
        "reason": None,
        "case_id": case_id,
        "duration_us": duration_us,
        "physics_dt_us": physics_dt_us,
        "reference": ref_summary,
        "candidate": cand_summary,
    }


def check_repeatability(ref_root: Path, repair_root: Path) -> dict[str, Any]:
    """Verify distinct repaired-latest attempt reproduces reference within <=1e-8 tolerances."""
    ref_root = Path(ref_root)
    repair_root = Path(repair_root)

    ref_summary = validate_and_score_run_dir(ref_root, check_hashes=True)
    rep_summary = validate_and_score_run_dir(repair_root, check_hashes=True)

    ref_case = _try_load_case(ref_root)
    rep_case = _try_load_case(repair_root)

    both_valid = bool(
        ref_summary["complete"]
        and ref_summary["valid"]
        and rep_summary["complete"]
        and rep_summary["valid"]
    )

    distinct_run_id = False
    compatible = False
    reason: str | None = None

    if not both_valid:
        reason = (
            f"invalid branch: ref={ref_summary['error']!r}, repair={rep_summary['error']!r}"
        )
    elif ref_case is None or rep_case is None:
        reason = "missing case.json in reference or repair branch"
    else:
        distinct_run_id = ref_case.get("run_id") != rep_case.get("run_id")
        if not distinct_run_id:
            reason = f"repair must have distinct run_id from reference ({ref_case.get('run_id')!r})"
        elif ref_case.get("role") not in ("reference", "nominal") or ref_case.get("policy") != "latest":
            reason = f"unexpected reference role/policy: {ref_case.get('role')!r}/{ref_case.get('policy')!r}"
        elif rep_case.get("role") != "repair" or rep_case.get("policy") != "latest":
            reason = f"repair branch must have role='repair' and policy='latest', got {rep_case.get('role')!r}/{rep_case.get('policy')!r}"
        elif _case_compatibility_payload(ref_case) != _case_compatibility_payload(rep_case):
            reason = "repair case physical/fault/dt settings differ from reference"
        elif ref_summary["source"] != rep_summary["source"]:
            reason = "repair source revision differs from reference"
        elif ref_summary["environment"] != rep_summary["environment"]:
            reason = "repair environment identity differs from reference"
        else:
            compatible = True

    if not (both_valid and compatible and distinct_run_id):
        return {
            "passed": False,
            "compatible": compatible,
            "valid": both_valid,
            "distinct_run_id": distinct_run_id,
            "max_pos_diff_m": None,
            "max_vel_diff_mps": None,
            "max_roll_diff_rad": None,
            "tolerance_pos_m": REPEATABILITY_POS_TOL_M,
            "tolerance_vel_mps": REPEATABILITY_VEL_TOL_MPS,
            "tolerance_roll_rad": REPEATABILITY_ROLL_TOL_RAD,
            "reason": reason,
        }

    ref_rows, err1 = _parse_trace_csv(ref_root / "margin" / "trace.csv")
    rep_rows, err2 = _parse_trace_csv(repair_root / "margin" / "trace.csv")
    if ref_rows is None or rep_rows is None or err1 is not None or err2 is not None:
        return {
            "passed": False,
            "compatible": True,
            "valid": False,
            "distinct_run_id": True,
            "max_pos_diff_m": None,
            "max_vel_diff_mps": None,
            "max_roll_diff_rad": None,
            "tolerance_pos_m": REPEATABILITY_POS_TOL_M,
            "tolerance_vel_mps": REPEATABILITY_VEL_TOL_MPS,
            "tolerance_roll_rad": REPEATABILITY_ROLL_TOL_RAD,
            "reason": err1 or err2 or "failed parsing trace.csv",
        }
    if len(ref_rows) != len(rep_rows):
        return {
            "passed": False,
            "compatible": False,
            "valid": True,
            "distinct_run_id": True,
            "max_pos_diff_m": None,
            "max_vel_diff_mps": None,
            "max_roll_diff_rad": None,
            "tolerance_pos_m": REPEATABILITY_POS_TOL_M,
            "tolerance_vel_mps": REPEATABILITY_VEL_TOL_MPS,
            "tolerance_roll_rad": REPEATABILITY_ROLL_TOL_RAD,
            "reason": f"trace length mismatch: {len(ref_rows)} vs {len(rep_rows)}",
        }

    max_pos_diff = 0.0
    max_vel_diff = 0.0
    max_roll_diff = 0.0
    for r1, r2 in zip(ref_rows, rep_rows):
        if r1[0] != r2[0] or r1[1] != r2[1]:
            return {
                "passed": False,
                "compatible": False,
                "valid": True,
                "distinct_run_id": True,
                "max_pos_diff_m": None,
                "max_vel_diff_mps": None,
                "max_roll_diff_rad": None,
                "tolerance_pos_m": REPEATABILITY_POS_TOL_M,
                "tolerance_vel_mps": REPEATABILITY_VEL_TOL_MPS,
                "tolerance_roll_rad": REPEATABILITY_ROLL_TOL_RAD,
                "reason": f"timestamp mismatch at step {r1[0]} vs {r2[0]}",
            }
        dp = max(abs(r1[2] - r2[2]), abs(r1[3] - r2[3]), abs(r1[4] - r2[4]))
        dv = max(abs(r1[5] - r2[5]), abs(r1[6] - r2[6]), abs(r1[7] - r2[7]))
        dr = abs(r1[15] - r2[15])
        if dp > max_pos_diff:
            max_pos_diff = dp
        if dv > max_vel_diff:
            max_vel_diff = dv
        if dr > max_roll_diff:
            max_roll_diff = dr

    passed = (
        max_pos_diff <= REPEATABILITY_POS_TOL_M
        and max_vel_diff <= REPEATABILITY_VEL_TOL_MPS
        and max_roll_diff <= REPEATABILITY_ROLL_TOL_RAD
    )
    if not passed:
        reason = (
            f"repeatability exceeded tolerance: pos={max_pos_diff:.3e} m, "
            f"vel={max_vel_diff:.3e} m/s, roll={max_roll_diff:.3e} rad"
        )

    return {
        "passed": passed,
        "compatible": True,
        "valid": True,
        "distinct_run_id": True,
        "max_pos_diff_m": max_pos_diff,
        "max_vel_diff_mps": max_vel_diff,
        "max_roll_diff_rad": max_roll_diff,
        "tolerance_pos_m": REPEATABILITY_POS_TOL_M,
        "tolerance_vel_mps": REPEATABILITY_VEL_TOL_MPS,
        "tolerance_roll_rad": REPEATABILITY_ROLL_TOL_RAD,
        "reason": reason,
    }


def _event_lineage_signature(events: Sequence[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """Extract discrete scheduler/control lineage (event_seq, t_us, kind, IDs)."""
    sig: list[tuple[Any, ...]] = []
    for ev in events:
        kind = ev["kind"]
        seq = int(ev["event_seq"])
        t_us = int(ev["t_us"])
        if kind == "capture":
            sig.append((seq, t_us, "capture", int(ev["observation_id"])))
        elif kind == "replace":
            sig.append(
                (seq, t_us, "replace", int(ev["old_observation_id"]), int(ev["new_observation_id"]))
            )
        elif kind == "start":
            sig.append(
                (seq, t_us, "start", int(ev["observation_id"]), int(ev["required_service_us"]))
            )
        elif kind == "ready":
            sig.append((seq, t_us, "ready", int(ev["observation_id"])))
        elif kind == "guidance":
            sig.append((seq, t_us, "guidance", int(ev["guidance_id"]), int(ev["observation_id"])))
        elif kind == "command":
            sig.append(
                (
                    seq,
                    t_us,
                    "command",
                    int(ev["command_id"]),
                    int(ev["guidance_id"]),
                    int(ev["observation_id"]),
                )
            )
    return sig


def check_event_lineage_invariance(run_2ms_root: Path, run_1ms_root: Path) -> bool:
    """Verify identical scheduler/control event lineage (t_us, kind, IDs) across dt=2ms and dt=1ms."""
    run_2ms_root = Path(run_2ms_root)
    run_1ms_root = Path(run_1ms_root)

    s2 = validate_and_score_run_dir(run_2ms_root, check_hashes=True)
    s1 = validate_and_score_run_dir(run_1ms_root, check_hashes=True)
    if not (s2["valid"] and s2["complete"] and s1["valid"] and s1["complete"]):
        return False

    c2 = _try_load_case(run_2ms_root)
    c1 = _try_load_case(run_1ms_root)
    if c2 is None or c1 is None:
        return False
    if {c2.get("physics_dt_us"), c1.get("physics_dt_us")} != {2000, 1000}:
        return False
    for key in ("policy", "onset_us", "duration_us", "evidence_mode", "model"):
        if c2.get(key) != c1.get(key):
            return False

    ev2, err2 = _parse_events_jsonl(run_2ms_root / "margin" / "events.jsonl")
    ev1, err1 = _parse_events_jsonl(run_1ms_root / "margin" / "events.jsonl")
    if ev2 is None or ev1 is None or err2 is not None or err1 is not None:
        return False

    return _event_lineage_signature(ev2) == _event_lineage_signature(ev1)


def compare_refinement_branch(run_2ms_root: Path, run_1ms_root: Path) -> dict[str, Any]:
    """Compare one 2 ms baseline branch against its 1 ms physics refinement (Gate G12).

    Requires both branches valid/complete, matching policy/onset/duration/model/source/environment,
    identical overall verdict, decisive clearance diff <= 1 mm, every monitor diff < guard,
    and identical discrete event lineage.
    """
    run_2ms_root = Path(run_2ms_root)
    run_1ms_root = Path(run_1ms_root)

    s2 = validate_and_score_run_dir(run_2ms_root, check_hashes=True)
    s1 = validate_and_score_run_dir(run_1ms_root, check_hashes=True)
    c2 = _try_load_case(run_2ms_root)
    c1 = _try_load_case(run_1ms_root)

    both_valid = bool(s2["complete"] and s2["valid"] and s1["complete"] and s1["valid"])
    compatible = False
    reason: str | None = None

    if not both_valid:
        reason = f"invalid branch: dt2ms={s2['error']!r}, dt1ms={s1['error']!r}"
    elif c2 is None or c1 is None:
        reason = "missing case.json in 2 ms or 1 ms branch"
    elif c2.get("physics_dt_us") != 2000 or c1.get("physics_dt_us") != 1000:
        reason = (
            f"expected (2000, 1000) us physics_dt_us, got "
            f"({c2.get('physics_dt_us')!r}, {c1.get('physics_dt_us')!r})"
        )
    elif any(
        c2.get(k) != c1.get(k)
        for k in ("policy", "onset_us", "duration_us", "evidence_mode", "model")
    ):
        reason = "case policy/onset/duration/model differs between 2 ms and 1 ms branches"
    elif s2["source"] != s1["source"]:
        reason = "source revision mismatch between 2 ms and 1 ms branches"
    elif s2["environment"] != s1["environment"]:
        reason = "environment identity mismatch between 2 ms and 1 ms branches"
    else:
        compatible = True

    if not (both_valid and compatible):
        return {
            "passed": False,
            "valid": both_valid,
            "compatible": compatible,
            "overall_2ms": s2["overall"],
            "overall_1ms": s1["overall"],
            "same_overall": False,
            "clearance_2ms_m": s2["metrics"]["clearance_m"] if s2.get("metrics") else None,
            "clearance_1ms_m": s1["metrics"]["clearance_m"] if s1.get("metrics") else None,
            "clearance_diff_m": None,
            "clearance_within_1mm": False,
            "monitor_diffs": None,
            "max_monitor_diff_ratio": None,
            "all_monitors_below_guard": False,
            "lineage_invariant": False,
            "reason": reason,
        }

    req2 = s2["requirements"]
    req1 = s1["requirements"]
    monitor_diffs: dict[str, dict[str, Any]] = {}
    max_ratio = 0.0
    all_below_guard = True
    for name in ("clearance", "altitude", "tilt", "recovery_position", "recovery_speed"):
        v2 = float(req2[name]["value"])
        v1 = float(req1[name]["value"])
        guard = float(req2[name]["guard"])
        diff = abs(v1 - v2)
        below = diff < guard
        if not below:
            all_below_guard = False
        ratio = diff / guard if guard > 0.0 else math.inf
        if ratio > max_ratio:
            max_ratio = ratio
        monitor_diffs[name] = {
            "diff": diff,
            "guard": guard,
            "unit": req2[name]["unit"],
            "below_guard": below,
            "verdict_2ms": req2[name]["verdict"],
            "verdict_1ms": req1[name]["verdict"],
        }

    clearance_2ms = float(s2["metrics"]["clearance_m"])
    clearance_1ms = float(s1["metrics"]["clearance_m"])
    clearance_diff = abs(clearance_1ms - clearance_2ms)
    clearance_within_1mm = clearance_diff <= REFINEMENT_CLEARANCE_DIFF_TOL_M
    same_overall = s2["overall"] == s1["overall"]
    lineage_invariant = check_event_lineage_invariance(run_2ms_root, run_1ms_root)

    failures: list[str] = []
    if not same_overall:
        failures.append(f"overall verdict changed ({s2['overall']} -> {s1['overall']})")
    if not clearance_within_1mm:
        failures.append(
            f"clearance diff {clearance_diff * 1000.0:.4f} mm > "
            f"{REFINEMENT_CLEARANCE_DIFF_TOL_M * 1000.0:.1f} mm"
        )
    if not all_below_guard:
        bad = [k for k, info in monitor_diffs.items() if not info["below_guard"]]
        failures.append(f"monitor diff(s) reached/exceeded guard: {', '.join(bad)}")
    if not lineage_invariant:
        failures.append("discrete event lineage diverged between 2 ms and 1 ms")

    passed = len(failures) == 0
    return {
        "passed": passed,
        "valid": True,
        "compatible": True,
        "overall_2ms": s2["overall"],
        "overall_1ms": s1["overall"],
        "same_overall": same_overall,
        "clearance_2ms_m": clearance_2ms,
        "clearance_1ms_m": clearance_1ms,
        "clearance_diff_m": clearance_diff,
        "clearance_within_1mm": clearance_within_1mm,
        "monitor_diffs": monitor_diffs,
        "max_monitor_diff_ratio": max_ratio,
        "all_monitors_below_guard": all_below_guard,
        "lineage_invariant": lineage_invariant,
        "reason": "; ".join(failures) if failures else None,
    }


def compare_refinement_pair(
    ref_2ms_root: Path,
    cand_2ms_root: Path,
    ref_1ms_root: Path,
    cand_1ms_root: Path,
) -> dict[str, Any]:
    """Compare a 2 ms pair against its 1 ms refinement pair (Gate G12)."""
    pair_2ms = classify_pair(ref_2ms_root, cand_2ms_root)
    pair_1ms = classify_pair(ref_1ms_root, cand_1ms_root)
    ref_cmp = compare_refinement_branch(ref_2ms_root, ref_1ms_root)
    cand_cmp = compare_refinement_branch(cand_2ms_root, cand_1ms_root)

    cls_2ms = pair_2ms["classification"]
    cls_1ms = pair_1ms["classification"]
    same_classification = (
        pair_2ms["valid"] and pair_1ms["valid"] and cls_2ms == cls_1ms
    )

    diffs = [
        d
        for d in (ref_cmp["clearance_diff_m"], cand_cmp["clearance_diff_m"])
        if d is not None
    ]
    max_clearance_diff = max(diffs) if diffs else None
    lineage_invariant = bool(ref_cmp["lineage_invariant"] and cand_cmp["lineage_invariant"])

    failures: list[str] = []
    if not pair_2ms["valid"]:
        failures.append(f"2 ms pair invalid/incomparable: {pair_2ms['reason']}")
    if not pair_1ms["valid"]:
        failures.append(f"1 ms pair invalid/incomparable: {pair_1ms['reason']}")
    if pair_2ms["valid"] and pair_1ms["valid"] and cls_2ms != cls_1ms:
        failures.append(f"pair classification changed ({cls_2ms} -> {cls_1ms})")
    if not ref_cmp["passed"]:
        failures.append(f"reference refinement failed: {ref_cmp['reason']}")
    if not cand_cmp["passed"]:
        failures.append(f"candidate refinement failed: {cand_cmp['reason']}")

    return {
        "passed": len(failures) == 0,
        "classification_2ms": cls_2ms,
        "classification_1ms": cls_1ms,
        "same_classification": same_classification,
        "max_clearance_diff_m": max_clearance_diff,
        "reference_clearance_diff_m": ref_cmp["clearance_diff_m"],
        "candidate_clearance_diff_m": cand_cmp["clearance_diff_m"],
        "lineage_invariant": lineage_invariant,
        "reference": ref_cmp,
        "candidate": cand_cmp,
        "reason": "; ".join(failures) if failures else None,
    }


def should_refine_shorter_neighbor(
    min_pair: dict[str, Any],
    neighbor_pair: dict[str, Any] | None,
    *,
    guard_factor: float = NEIGHBOR_REFINEMENT_GUARD_FACTOR,
) -> tuple[bool, str | None]:
    """Decide whether the shorter 10 ms neighbor of the confirmed minimum needs 1 ms refinement.

    Triggers when the selected minimum candidate's clearance margin or the shorter neighbor's
    clearance margin is within `guard_factor * POSITION_GUARD_M` (default 2x guard = 4 mm)
    of zero or of the +/-guard threshold, ensuring Gate G12 protects boundary-adjacent minima.
    """
    if neighbor_pair is None:
        return False, None

    threshold = guard_factor * POSITION_GUARD_M

    min_cand = min_pair.get("candidate") or {}
    min_cand_metrics = min_cand.get("metrics") or {}
    min_cand_clr = min_cand_metrics.get("clearance_m")
    if _is_finite_number(min_cand_clr):
        val = float(min_cand_clr)
        if abs(val) <= threshold or abs(abs(val) - POSITION_GUARD_M) <= POSITION_GUARD_M:
            return (
                True,
                f"selected minimum {min_pair.get('case_id')} candidate clearance "
                f"({val * 1000.0:+.3f} mm) is within {guard_factor:g}x guard "
                f"({threshold * 1000.0:.3f} mm) of zero",
            )

    nb_cand = neighbor_pair.get("candidate") or {}
    nb_cand_metrics = nb_cand.get("metrics") or {}
    nb_cand_clr = nb_cand_metrics.get("clearance_m")
    if _is_finite_number(nb_cand_clr):
        val = float(nb_cand_clr)
        if abs(val) <= threshold or abs(val - POSITION_GUARD_M) <= threshold:
            return (
                True,
                f"shorter neighbor {neighbor_pair.get('case_id')} candidate clearance "
                f"({val * 1000.0:+.3f} mm) is close to the clearance guard",
            )

    if neighbor_pair.get("classification") == "INCONCLUSIVE":
        return True, f"shorter neighbor {neighbor_pair.get('case_id')} classification is INCONCLUSIVE"

    return False, None


def compute_minimum_witness(pair_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Exhaustively compute the 0..500 ms (10 ms grid) minimum clearance-regression witness.

    Never assumes monotonicity or binary-searches. Conforms to report.schema.json `minimum`.
    """
    by_duration: dict[int, dict[str, Any]] = {}
    duplicate_durations: set[int] = set()
    for pair in pair_results:
        d = pair.get("duration_us")
        if _is_strict_int(d) and MINIMUM_GRID_START_US <= d <= MINIMUM_GRID_END_US:
            if d in by_duration:
                duplicate_durations.add(d)
            else:
                by_duration[d] = pair

    first_eligible: int | None = None
    unresolved_all: list[int] = []

    for d_us in range(MINIMUM_GRID_START_US, MINIMUM_GRID_END_US + 1, MINIMUM_GRID_STEP_US):
        if d_us in duplicate_durations:
            unresolved_all.append(d_us)
            continue
        pair = by_duration.get(d_us)
        if pair is None:
            unresolved_all.append(d_us)
            continue

        classification = pair.get("classification")
        ref = pair.get("reference")
        cand = pair.get("candidate")
        compatible = bool(pair.get("compatible", False))

        if (
            not compatible
            or not isinstance(ref, dict)
            or not isinstance(cand, dict)
            or not (ref.get("complete") and ref.get("valid"))
            or not (cand.get("complete") and cand.get("valid"))
            or classification in ("INVALID", "INCOMPARABLE")
        ):
            unresolved_all.append(d_us)
            continue

        ref_overall = ref.get("overall")
        cand_reqs = cand.get("requirements") or {}
        cand_clearance = (cand_reqs.get("clearance") or {}).get("verdict")

        # Predicate P(d): ref overall PASS AND cand clearance FAIL
        if ref_overall == "PASS" and cand_clearance == "FAIL":
            if first_eligible is None:
                first_eligible = d_us
        elif ref_overall == "FAIL" or cand_clearance == "PASS":
            # Conclusively false predicate (includes BOTH_PASS, BOTH_FAIL, OTHER_REGRESSION,
            # REFERENCE_ONLY_FAIL, and inconclusive combos where one conjunct is conclusively false)
            continue
        else:
            unresolved_all.append(d_us)

    unresolved_below = [u for u in unresolved_all if first_eligible is None or u < first_eligible]

    if first_eligible is not None and not unresolved_below:
        status = "CONFIRMED"
        duration_out: int | None = first_eligible
        label = (
            f"{first_eligible // 1000} ms (smallest tested duration on the 10 ms grid "
            f"at onset 3.70 s, within 0..500 ms)"
        )
    elif first_eligible is not None:
        status = "UNRESOLVED"
        duration_out = first_eligible
        gaps_ms = ", ".join(str(u // 1000) for u in unresolved_below)
        label = (
            f"{first_eligible // 1000} ms — smallest confirmed witness; minimum unresolved "
            f"on the 10 ms grid at onset 3.70 s, within 0..500 ms "
            f"(unresolved lower durations: {gaps_ms} ms)"
        )
    elif not unresolved_all:
        status = "NONE"
        duration_out = None
        label = (
            "No clearance regression on the 10 ms grid at onset 3.70 s, within 0..500 ms (NONE)"
        )
    else:
        status = "UNRESOLVED"
        duration_out = None
        label = (
            f"No confirmed clearance regression; minimum unresolved on the 10 ms grid "
            f"at onset 3.70 s, within 0..500 ms ({len(unresolved_all)} unresolved grid point(s))"
        )

    return {
        "status": status,
        "duration_us": duration_out,
        "onset_us": ONSET_US,
        "range_us": [MINIMUM_GRID_START_US, MINIMUM_GRID_END_US],
        "step_us": MINIMUM_GRID_STEP_US,
        "unresolved_duration_us": sorted(set(unresolved_all)),
        "label": label,
    }


DRIFT_THRESHOLD_M = 0.010  # 10 mm stored-reference trajectory or clearance drift flag
STATE_DIVERGENCE_EPS_M = 1e-6


def reconstruct_queue_depth_series(
    events: Sequence[dict[str, Any]],
    timestamps_us: Sequence[int],
) -> tuple[list[int], int]:
    """Reconstruct exact observation-worker waiting queue depth at every canonical timestamp.

    Uses the exact event_seq ordering from events.jsonl (capture enqueues, replace overwrites
    single latest-pending waiting slot, start dequeues into the active service slot).
    Returns (queue_depth_per_timestamp, peak_queue_depth).
    """
    n_ev = len(events)
    ev_idx = 0
    waiting = 0
    peak = 0
    out: list[int] = []

    for t_us in timestamps_us:
        while ev_idx < n_ev and int(events[ev_idx]["t_us"]) <= t_us:
            kind = events[ev_idx].get("kind")
            if kind == "capture":
                waiting += 1
            elif kind in ("start", "replace"):
                if waiting > 0:
                    waiting -= 1
            # ready/guidance/command do not change waiting count
            ev_idx += 1
        if waiting > peak:
            peak = waiting
        out.append(waiting)

    return out, peak


def _stl_robustness_from_summary(summary: dict[str, Any]) -> dict[str, float]:
    """Compute signed quantitative STL-style safety robustness margins for all 5 monitors.

    Positive values indicate margin inside the safe specification; negative values indicate
    violation magnitude normalized by the specification scale.
    """
    m = summary["metrics"]
    clr_scale = BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M  # 0.57 m
    alt_half_span = 0.5 * (ALTITUDE_MAX_M - ALTITUDE_MIN_M)  # 1.25 m
    alt_margin_m = min(
        float(m["min_z_m"]) - ALTITUDE_MIN_M,
        ALTITUDE_MAX_M - float(m["max_z_m"]),
    )
    tilt_deg = float(m["max_abs_roll_rad"]) * (180.0 / math.pi)
    tilt_limit_deg = TILT_LIMIT_RAD * (180.0 / math.pi)

    norm = {
        "clearance": float(m["clearance_m"]) / clr_scale,
        "altitude": alt_margin_m / alt_half_span,
        "tilt": (tilt_limit_deg - tilt_deg) / tilt_limit_deg,
        "recovery_position": (
            RECOVERY_POSITION_LIMIT_M - float(m["recovery_position_max_m"])
        )
        / RECOVERY_POSITION_LIMIT_M,
        "recovery_speed": (
            RECOVERY_SPEED_LIMIT_MPS - float(m["recovery_speed_max_mps"])
        )
        / RECOVERY_SPEED_LIMIT_MPS,
    }
    norm["rho_min"] = min(norm.values())
    return norm


def analyze_pair_drift(
    ref_root: Path,
    cand_root: Path,
    *,
    drift_threshold_m: float = DRIFT_THRESHOLD_M,
) -> dict[str, Any]:
    """Compute exact stored-reference drift, first-divergence causality, and AoI excess.

    Compares a validated candidate run (FIFO) against its paired stored reference (latest-pending)
    strictly from canonical on-disk trace.csv, events.jsonl, and summary.json artifacts.
    """
    ref_root = Path(ref_root)
    cand_root = Path(cand_root)

    pair = classify_pair(ref_root, cand_root)
    if not (pair["valid"] and pair["compatible"]):
        return {
            "valid": False,
            "classification": pair["classification"],
            "drift_status": pair["classification"],
            "reason": pair["reason"],
        }

    ref_sum = pair["reference"]
    cand_sum = pair["candidate"]
    ref_case = load_strict_json(ref_root / "margin" / "case.json")
    cand_case = load_strict_json(cand_root / "margin" / "case.json")

    ref_rows, ref_tr_err = _parse_trace_csv(ref_root / "margin" / "trace.csv")
    cand_rows, cand_tr_err = _parse_trace_csv(cand_root / "margin" / "trace.csv")
    if ref_tr_err or cand_tr_err or ref_rows is None or cand_rows is None:
        return {
            "valid": False,
            "classification": "INVALID",
            "drift_status": "INVALID",
            "reason": f"trace load error: ref={ref_tr_err}, cand={cand_tr_err}",
        }
    if len(ref_rows) != len(cand_rows):
        return {
            "valid": False,
            "classification": "INCOMPARABLE",
            "drift_status": "INCOMPARABLE",
            "reason": f"trace length mismatch: {len(ref_rows)} vs {len(cand_rows)}",
        }

    ref_events, ref_ev_err = _parse_events_jsonl(ref_root / "margin" / "events.jsonl")
    cand_events, cand_ev_err = _parse_events_jsonl(cand_root / "margin" / "events.jsonl")
    if ref_ev_err or cand_ev_err or ref_events is None or cand_events is None:
        return {
            "valid": False,
            "classification": "INVALID",
            "drift_status": "INVALID",
            "reason": f"events load error: ref={ref_ev_err}, cand={cand_ev_err}",
        }

    onset_us = int(ref_case["onset_us"])
    duration_us = int(ref_case["duration_us"])
    dt_us = int(ref_case["physics_dt_us"])
    recovery_us = onset_us + duration_us

    ref_cap_t: dict[int, int] = {-1: 0}
    for ev in ref_events:
        if ev["kind"] == "capture":
            ref_cap_t[int(ev["observation_id"])] = int(ev["t_us"])

    cand_cap_t: dict[int, int] = {-1: 0}
    for ev in cand_events:
        if ev["kind"] == "capture":
            cand_cap_t[int(ev["observation_id"])] = int(ev["t_us"])

    timestamps = [int(r[1]) for r in ref_rows]
    _, ref_peak_queue = reconstruct_queue_depth_series(ref_events, timestamps)
    cand_queue_series, cand_peak_queue = reconstruct_queue_depth_series(cand_events, timestamps)

    # First queue-policy divergence (first replace event in latest-pending during pause)
    first_queue_div_us: int | None = None
    for ev in ref_events:
        if ev["kind"] == "replace":
            first_queue_div_us = int(ev["t_us"])
            break

    max_pos_drift_m = 0.0
    max_pos_drift_t_us = 0
    max_y_drift_m = 0.0
    max_y_drift_t_us = 0
    max_roll_drift_rad = 0.0
    max_clearance_deficit_m = 0.0
    max_clearance_deficit_t_us = 0
    sum_sq_pos_drift = 0.0

    first_ctrl_div_us: int | None = None
    first_ctrl_div_obs_ref: int | None = None
    first_ctrl_div_obs_cand: int | None = None
    first_state_div_us: int | None = None
    first_drift_flag_us: int | None = None

    # Exact closed-form integral of post-recovery excess AoI:
    # On each ending interval (t_{i-1}, t_i], applied obs IDs are constant, so
    # age_cand(t) - age_ref(t) = cap_t(obs_ref_i) - cap_t(obs_cand_i) identically!
    post_rec_excess_us2 = 0
    total_excess_us2 = 0
    ref_first_fresh_us: int | None = None
    cand_first_fresh_us: int | None = None

    for idx, (rr, cr) in enumerate(zip(ref_rows, cand_rows)):
        t_us = int(rr[1])
        dx = float(cr[2]) - float(rr[2])
        dy = float(cr[3]) - float(rr[3])
        dz = float(cr[4]) - float(rr[4])
        pos_drift = math.sqrt(dx * dx + dy * dy + dz * dz)
        y_drift = abs(dy)
        roll_drift = abs(float(cr[15]) - float(rr[15]))
        clr_deficit = float(rr[22]) - float(cr[22])

        sum_sq_pos_drift += pos_drift * pos_drift
        if pos_drift > max_pos_drift_m:
            max_pos_drift_m = pos_drift
            max_pos_drift_t_us = t_us
        if y_drift > max_y_drift_m:
            max_y_drift_m = y_drift
            max_y_drift_t_us = t_us
        if roll_drift > max_roll_drift_rad:
            max_roll_drift_rad = roll_drift
        if clr_deficit > max_clearance_deficit_m:
            max_clearance_deficit_m = clr_deficit
            max_clearance_deficit_t_us = t_us

        ref_obs = int(rr[21])
        cand_obs = int(cr[21])
        if first_ctrl_div_us is None and ref_obs != cand_obs:
            first_ctrl_div_us = t_us
            first_ctrl_div_obs_ref = ref_obs
            first_ctrl_div_obs_cand = cand_obs
        if first_state_div_us is None and pos_drift > STATE_DIVERGENCE_EPS_M:
            first_state_div_us = t_us
        if first_drift_flag_us is None and pos_drift >= drift_threshold_m:
            first_drift_flag_us = t_us

        if idx > 0:
            cap_ref = ref_cap_t[ref_obs]
            cap_cand = cand_cap_t[cand_obs]
            excess_us = cap_ref - cap_cand
            if excess_us > 0:
                total_excess_us2 += excess_us * dt_us
                if t_us > recovery_us:
                    post_rec_excess_us2 += excess_us * dt_us

        if duration_us > 0 and t_us >= recovery_us:
            if ref_first_fresh_us is None and ref_cap_t[ref_obs] >= recovery_us:
                ref_first_fresh_us = t_us
            if cand_first_fresh_us is None and cand_cap_t[cand_obs] >= recovery_us:
                cand_first_fresh_us = t_us

    rms_pos_drift_m = math.sqrt(sum_sq_pos_drift / len(ref_rows))
    ref_min_clr = float(ref_sum["metrics"]["clearance_m"])
    cand_min_clr = float(cand_sum["metrics"]["clearance_m"])
    clearance_loss_m = ref_min_clr - cand_min_clr

    ref_snap_ms = (
        (ref_first_fresh_us - recovery_us) / 1000.0
        if (duration_us > 0 and ref_first_fresh_us is not None)
        else 0.0
    )
    fifo_drain_ms = (
        (cand_first_fresh_us - recovery_us) / 1000.0
        if (duration_us > 0 and cand_first_fresh_us is not None)
        else 0.0
    )

    classification = str(pair["classification"])
    if classification in ("CLEARANCE_REGRESSION", "OTHER_REGRESSION"):
        drift_status = "DRIFT_BREACH"
    elif classification == "BOTH_FAIL":
        drift_status = "BOTH_FAIL_DRIFT"
    elif classification == "BOTH_PASS":
        if max_pos_drift_m >= drift_threshold_m or clearance_loss_m >= drift_threshold_m:
            drift_status = "DRIFT_SUBTHRESHOLD"
        else:
            drift_status = "ZERO_DRIFT"
    else:
        drift_status = classification

    ref_stl = _stl_robustness_from_summary(ref_sum)
    cand_stl = _stl_robustness_from_summary(cand_sum)
    ref_dsnr = compute_branch_directional_snr(ref_rows, ref_events, recovery_us=recovery_us)
    cand_dsnr = compute_branch_directional_snr(cand_rows, cand_events, recovery_us=recovery_us)

    return {
        "valid": True,
        "case_id": str(ref_case["case_id"]),
        "duration_us": duration_us,
        "onset_us": onset_us,
        "recovery_us": recovery_us,
        "classification": classification,
        "drift_status": drift_status,
        "drift_flagged": drift_status != "ZERO_DRIFT",
        "drift_threshold_m": drift_threshold_m,
        "max_pos_drift_m": max_pos_drift_m,
        "max_pos_drift_t_us": max_pos_drift_t_us,
        "rms_pos_drift_m": rms_pos_drift_m,
        "max_y_drift_m": max_y_drift_m,
        "max_y_drift_t_us": max_y_drift_t_us,
        "max_roll_drift_deg": max_roll_drift_rad * (180.0 / math.pi),
        "clearance_loss_m": clearance_loss_m,
        "max_instant_clearance_deficit_m": max_clearance_deficit_m,
        "max_instant_clearance_deficit_t_us": max_clearance_deficit_t_us,
        "first_queue_divergence_us": first_queue_div_us,
        "first_control_divergence_us": first_ctrl_div_us,
        "first_control_divergence_obs_ref": first_ctrl_div_obs_ref,
        "first_control_divergence_obs_cand": first_ctrl_div_obs_cand,
        "first_state_divergence_us": first_state_div_us,
        "first_drift_flag_us": first_drift_flag_us,
        "ref_peak_queue_depth": ref_peak_queue,
        "cand_peak_queue_depth": cand_peak_queue,
        "ref_recovery_snap_ms": ref_snap_ms,
        "fifo_backlog_drain_ms": fifo_drain_ms,
        "post_recovery_staleness_excess_ms_s": post_rec_excess_us2 / 1e9,
        "total_staleness_excess_ms_s": total_excess_us2 / 1e9,
        "ref_peak_guidance_age_ms": int(ref_sum["metrics"]["max_guidance_age_us"]) / 1000.0,
        "cand_peak_guidance_age_ms": int(cand_sum["metrics"]["max_guidance_age_us"]) / 1000.0,
        "stl_robustness": {
            "reference": ref_stl,
            "candidate": cand_stl,
        },
        "dsnr": {
            "reference": ref_dsnr,
            "candidate": cand_dsnr,
        },
        "cand_queue_depth_at_recovery": (
            cand_queue_series[recovery_us // dt_us] if (recovery_us // dt_us) < len(cand_queue_series) else 0
        ),
    }


def _guidance_accel_vec(y: float, vy: float, z: float, vz: float) -> tuple[float, float]:
    ay = max(
        -HORIZONTAL_ACCEL_LIMIT_MPS2,
        min(HORIZONTAL_ACCEL_LIMIT_MPS2, -GUIDANCE_KP_Y * y - GUIDANCE_KD_Y * vy),
    )
    az = max(
        -VERTICAL_FEEDBACK_LIMIT_MPS2,
        min(VERTICAL_FEEDBACK_LIMIT_MPS2, -GUIDANCE_KP_Z * (z - 2.0) - GUIDANCE_KD_Z * vz),
    )
    return ay, az


def compute_directional_snr_from_vectors(
    ideal_vecs: Sequence[tuple[float, float]],
    applied_vecs: Sequence[tuple[float, float]],
    timestamps_us: Sequence[int],
    *,
    recovery_us: int = ONSET_US + 500_000,
    min_ideal_norm: float = 0.05,
) -> dict[str, Any]:
    """Compute Closed-Loop Directional SNR (dSNR) and phase-reversal metrics.

    Vector decomposition follows Willsey et al. (Nature Medicine 31, Jan 2025,
    doi:10.1038/s41591-024-03341-8): each applied command vector u_hat is projected onto
    the unit ideal stabilizing direction e* = u* / ||u*|| into parallel signal u_s and
    orthogonal / anti-phase noise u_n, with dSNR = E[u_s] / sqrt(E[||u_n||^2]).
    """
    post_start = recovery_us
    post_end = recovery_us + 1_050_000  # 1.05 s post-recovery window covering drain & excursion
    event_start = 3_000_000
    event_end = 6_500_000

    def _agg(mask_lo: int, mask_hi: int) -> tuple[float, float, int]:
        sig_sum = 0.0
        noise_sq_sum = 0.0
        rev_count = 0
        n = 0
        for t_us, (iy, iz), (ay, az) in zip(timestamps_us, ideal_vecs, applied_vecs):
            if t_us < mask_lo or t_us > mask_hi:
                continue
            inorm = math.hypot(iy, iz)
            if inorm < min_ideal_norm:
                continue
            ey = iy / inorm
            ez = iz / inorm
            proj = ay * ey + az * ez
            if proj < 0.0:
                rev_count += 1
            sig = proj if proj > 0.0 else 0.0
            ny = ay - sig * ey
            nz = az - sig * ez
            sig_sum += sig
            noise_sq_sum += ny * ny + nz * nz
            n += 1
        if n == 0:
            return 0.0, 0.0, 0
        mean_sig = sig_sum / n
        rms_noise = math.sqrt(noise_sq_sum / n)
        dsnr = min(99.9, mean_sig / max(rms_noise, 1e-4))
        return dsnr, rev_count / n, n

    event_dsnr, event_rev, event_n = _agg(event_start, event_end)
    post_dsnr, post_rev, post_n = _agg(post_start, post_end)
    drain_dsnr, drain_rev, drain_n = _agg(post_start, post_start + 220_000)

    # First post-recovery phase-reversal timestamp (command actively opposes ideal correction)
    first_rev_us: int | None = None
    for t_us, (iy, iz), (ay, az) in zip(timestamps_us, ideal_vecs, applied_vecs):
        if t_us < post_start or t_us > post_end:
            continue
        inorm = math.hypot(iy, iz)
        if inorm < 0.15:
            continue
        if (ay * iy + az * iz) < 0.0:
            first_rev_us = int(t_us)
            break

    return {
        "event_window_dsnr": round(event_dsnr, 3),
        "post_recovery_dsnr": round(post_dsnr, 3),
        "drain_window_dsnr": round(drain_dsnr, 3),
        "post_recovery_phase_reversal_pct": round(post_rev * 100.0, 2),
        "drain_phase_reversal_pct": round(drain_rev * 100.0, 2),
        "first_post_recovery_reversal_us": first_rev_us,
        "samples_event": event_n,
        "samples_post_recovery": post_n,
        "samples_drain": drain_n,
    }


def compute_branch_directional_snr(
    trace_rows: Sequence[tuple[Any, ...]],
    events: Sequence[dict[str, Any]],
    *,
    recovery_us: int = ONSET_US + 500_000,
) -> dict[str, Any]:
    """Compute Closed-Loop Directional SNR (dSNR) for a recorded MARGIN branch."""
    obs_state: dict[int, tuple[float, float, float, float]] = {-1: (0.0, 0.0, 2.0, 0.0)}
    for ev in events:
        if ev.get("kind") == "capture":
            oid = int(ev["observation_id"])
            pos = ev["position_m"]
            vel = ev["velocity_mps"]
            obs_state[oid] = (float(pos[0]), float(vel[0]), float(pos[1]), float(vel[1]))

    ideal_vecs: list[tuple[float, float]] = []
    applied_vecs: list[tuple[float, float]] = []
    timestamps: list[int] = []
    for row in trace_rows:
        t_us = int(row[1])
        y_m, z_m = float(row[3]), float(row[4])
        vy_mps, vz_mps = float(row[6]), float(row[7])
        oid = int(row[21])
        oy, ovy, oz, ovz = obs_state.get(oid, (0.0, 0.0, 2.0, 0.0))
        timestamps.append(t_us)
        ideal_vecs.append(_guidance_accel_vec(y_m, vy_mps, z_m, vz_mps))
        applied_vecs.append(_guidance_accel_vec(oy, ovy, oz, ovz))

    return compute_directional_snr_from_vectors(
        ideal_vecs,
        applied_vecs,
        timestamps,
        recovery_us=recovery_us,
    )
