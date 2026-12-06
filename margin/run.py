"""Native Elodin v0.22.0 hover execution, scalar controller, evidence writer, `margin run`, and `margin verify`."""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import sys
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import elodin as el
import numpy as np

from margin.analysis import (
    PAIR_CLASSIFICATIONS,
    PLANAR_INVARIANT_TOL,
    QUATERNION_NORM_TOL,
    REPEATABILITY_POS_TOL_M,
    REPEATABILITY_ROLL_TOL_RAD,
    REPEATABILITY_VEL_TOL_MPS,
    SUMMARY_SCHEMA_ID,
    TRACE_COLUMNS,
    _HEX64_RE,
    _is_finite_number,
    _is_strict_int,
    _validate_environment_record,
    _validate_source_record,
    analyze_pair_drift,
    build_invalid_summary,
    check_repeatability,
    classify_pair,
    load_strict_json,
    sha256_file,
    validate_and_score_run_dir,
)
from margin.model import (
    ATTITUDE_PERIOD_US,
    BOUNDARY_HALF_WIDTH_M,
    DURATION_STEP_US,
    EVIDENCE_MODE,
    EXCLUSION_RADIUS_M,
    FIFO_CAPACITY,
    GRAVITY_MPS2,
    GUIDANCE_KD_Y,
    GUIDANCE_KD_Z,
    GUIDANCE_KP_Y,
    GUIDANCE_KP_Z,
    GUIDANCE_PERIOD_US,
    HORIZON_US,
    HORIZONTAL_ACCEL_LIMIT_MPS2,
    HOVER_ROTOR_THRUST_N,
    HOVER_TOTAL_THRUST_N,
    MASS_KG,
    MAX_DURATION_US,
    MIN_DURATION_US,
    MODEL_CONSTANTS,
    MOTOR_TAU_S,
    OBSERVATION_PERIOD_US,
    ONSET_US,
    POSITION_GUARD_M,
    PROJECTED_LEVER_M,
    ROLL_KD_NMS,
    ROLL_KP_NM,
    SERVICE_US,
    SPEED_GUARD_MPS,
    THRUST_MAX_PER_ROTOR_N,
    THRUST_MIN_N,
    TILT_GUARD_RAD,
    TILT_LIMIT_RAD,
    TOTAL_THRUST_LIMIT_N,
    VALID_DT_US,
    VERTICAL_FEEDBACK_LIMIT_MPS2,
    CaseValidationError,
    _exact_equal_json_value,
    advance_motor,
    build_hover_world,
    gust_accel_mps2,
    make_case_dict,
    validate_case_dict,
)
from margin.runtime import (
    REPO_ROOT,
    IncompatibleRuntimeError,
    allocate_port_block,
    collect_environment,
    ensure_cranelift_backend,
    git_source_identity,
)
from margin.timing import ObservationWorker

INCIDENT_MANIFEST_SCHEMA_ID = "margin.recovery.incident_manifest.v2"
REGRESSION_SCHEMA_ID = "margin.recovery.regression.v2"
VERIFY_RESULT_SCHEMA_ID = "margin.recovery.verify.v2"
HEADLINE_CASE_ID = "d0500"
HEADLINE_DURATION_US = 500_000

EXIT_OK = 0
EXIT_VERIFY_CHANGED = 1
EXIT_INVALID = 2
EXIT_INCOMPATIBLE = 3

_REGRESSION_ROLES: tuple[str, ...] = ("reference", "candidate", "repair")
_EXPECTED_VERDICTS: tuple[str, ...] = ("PASS", "FAIL", "INCONCLUSIVE")
_EXPECTED_PAIR_CLASSIFICATIONS: tuple[str, ...] = tuple(
    c for c in PAIR_CLASSIFICATIONS if c not in ("INVALID", "INCOMPARABLE")
)
_FROZEN_REGRESSION_POLICIES: dict[str, str] = {
    "reference": "latest",
    "candidate": "fifo",
    "repair": "latest",
}
_FROZEN_THRESHOLDS_AND_GUARDS: dict[str, float] = {
    "clearance_guard_m": POSITION_GUARD_M,
    "altitude_guard_m": POSITION_GUARD_M,
    "tilt_guard_rad": TILT_GUARD_RAD,
    "recovery_position_guard_m": POSITION_GUARD_M,
    "recovery_speed_guard_mps": SPEED_GUARD_MPS,
    "repeatability_pos_tol_m": REPEATABILITY_POS_TOL_M,
    "repeatability_vel_tol_mps": REPEATABILITY_VEL_TOL_MPS,
    "repeatability_roll_tol_rad": REPEATABILITY_ROLL_TOL_RAD,
}


class OverwriteRefusedError(RuntimeError):
    """Raised when a run attempts to overwrite an existing completed run directory."""


def _clip(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _atomic_write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _atomic_write_json(dest: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    _atomic_write_text(dest, encoded)


def _atomic_write_events_jsonl(dest: Path, events: list[dict[str, Any]]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for ev in events:
                f.write(json.dumps(ev, allow_nan=False, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _atomic_write_trace_csv(dest: Path, rows: list[tuple[Any, ...]]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(TRACE_COLUMNS)
            for row in rows:
                formatted: list[str] = []
                for idx, val in enumerate(row):
                    if idx in (0, 1, 20, 21):
                        formatted.append(str(int(val)))
                    else:
                        fv = float(val)
                        if not math.isfinite(fv):
                            raise ValueError(
                                f"non-finite value {fv!r} in trace column {TRACE_COLUMNS[idx]} at step {row[0]}"
                            )
                        formatted.append(repr(fv))
                writer.writerow(formatted)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _check_run_root_not_completed(run_root: Path) -> None:
    margin_dir = run_root / "margin"
    summary_path = margin_dir / "summary.json"
    if summary_path.exists():
        raise OverwriteRefusedError(
            f"refusing to overwrite existing run evidence at {summary_path}"
        )


def _run_world_with_runtime_setup(
    world: el.World,
    system: el.System,
    *,
    dt_us: int,
    max_ticks: int,
    pre_step: Any,
    post_step: Any,
    is_canceled: Any,
    db_path: Path | None,
    managed_by_mc: bool,
) -> None:
    rate_hz = 1_000_000.0 / dt_us
    run_kwargs: dict[str, Any] = {
        "simulation_rate": rate_hz,
        "telemetry_rate": rate_hz,
        "max_ticks": max_ticks,
        "interactive": False,
        "is_canceled": is_canceled,
        "pre_step": pre_step,
        "post_step": post_step,
        "backend": "cranelift",
    }

    if managed_by_mc:
        if db_path is not None:
            run_kwargs["db_path"] = str(db_path)
        world.run(system, **run_kwargs)
        return

    assert db_path is not None
    db_path.parent.mkdir(parents=True, exist_ok=True)
    run_kwargs["db_path"] = str(db_path)

    prev_argv = list(sys.argv)
    prev_path = os.environ.get("PATH", "")
    tools_bin = str((REPO_ROOT / ".tools" / "bin").resolve())
    port = allocate_port_block(4)
    try:
        sys.argv = ["margin-sim", "run", f"127.0.0.1:{port}"]
        if tools_bin not in prev_path.split(os.pathsep):
            os.environ["PATH"] = f"{tools_bin}{os.pathsep}{prev_path}"
        world.run(system, **run_kwargs)
    finally:
        sys.argv = prev_argv
        os.environ["PATH"] = prev_path


def evaluate_case(
    case: dict[str, Any],
    run_root: Path,
    *,
    db_path: Path | None = None,
    managed_by_mc: bool = False,
) -> dict[str, Any]:
    """Execute one frozen MARGIN v2 case natively on Elodin v0.22.0 and write margin/ evidence.

    Shared by `margin run`, `margin scan`, `margin verify`, and `sim_entry.py`.
    Refuses to overwrite an existing completed run root.
    """
    ensure_cranelift_backend()
    validate_case_dict(case)

    run_root = Path(run_root)
    _check_run_root_not_completed(run_root)

    env_record = collect_environment(REPO_ROOT, strict_pin=True)
    source_record = git_source_identity(REPO_ROOT)

    margin_dir = run_root / "margin"
    margin_dir.mkdir(parents=True, exist_ok=True)

    dt_us = int(case["physics_dt_us"])
    dt_s = dt_us / 1_000_000.0
    max_ticks = HORIZON_US // dt_us
    duration_us = int(case["duration_us"])
    onset_us = int(case["onset_us"])
    pauses: tuple[tuple[int, int], ...] = (
        () if duration_us == 0 else ((onset_us, onset_us + duration_us),)
    )

    worker = ObservationWorker(
        policy=case["policy"],
        pauses=pauses,
        dt_us=dt_us,
        horizon_us=HORIZON_US,
        observation_period_us=OBSERVATION_PERIOD_US,
        service_us=SERVICE_US,
        fifo_capacity=FIFO_CAPACITY,
        initial_state=(0.0, 0.0, 2.0, 0.0),
    )

    # Controller and actuator state
    f_plus = HOVER_ROTOR_THRUST_N
    f_minus = HOVER_ROTOR_THRUST_N
    u_plus = HOVER_ROTOR_THRUST_N
    u_minus = HOVER_ROTOR_THRUST_N
    phi_des = 0.0
    t_des = HOVER_TOTAL_THRUST_N
    current_guidance_id = -1
    current_guidance_obs_id = -1
    applied_command_id = -1
    applied_observation_id = -1

    rows: list[tuple[Any, ...]] = []
    pending_interval: tuple[int, float, float, float, float, int, int] | None = None
    fatal_error: str | None = None

    def _read_native_state(ctx: el.StepContext) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(ctx.read_component("drone.world_pos"))
        vel = np.asarray(ctx.read_component("drone.world_vel"))
        if pos.shape != (7,) or pos.dtype != np.float64:
            raise RuntimeError(f"unexpected drone.world_pos shape/dtype: {pos.shape}/{pos.dtype}")
        if vel.shape != (6,) or vel.dtype != np.float64:
            raise RuntimeError(f"unexpected drone.world_vel shape/dtype: {vel.shape}/{vel.dtype}")
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))):
            raise RuntimeError("non-finite native Body state read from StepContext")
        return pos, vel

    def pre_step(tick: int, ctx: el.StepContext) -> None:
        nonlocal f_plus, f_minus, u_plus, u_minus, phi_des, t_des
        nonlocal current_guidance_id, current_guidance_obs_id
        nonlocal applied_command_id, applied_observation_id
        nonlocal pending_interval, fatal_error

        if fatal_error is not None:
            return
        try:
            k = int(tick)
            t_us = k * dt_us
            pos, vel = _read_native_state(ctx)
            qx, qy, qz, qw, x_m, y_m, z_m = (float(v) for v in pos)
            wx, wy, wz, vx_mps, vy_mps, vz_mps = (float(v) for v in vel)
            roll_rad = 2.0 * math.atan2(qx, qw)

            if k == 0:
                rows.append(
                    (
                        0,
                        0,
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
                        f_plus,
                        f_minus,
                        u_plus,
                        u_minus,
                        -1,
                        -1,
                        BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M - abs(y_m),
                    )
                )

            # 1..4. Exact worker boundary order (credit -> ready -> pause -> capture -> dispatch)
            completed = worker.step_boundary(t_us, (y_m, vy_mps, z_m, vz_mps))

            # 5. Scalar guidance release (10 ms) — MUST NOT overwrite held 4 ms attitude command!
            if t_us % GUIDANCE_PERIOD_US == 0:
                guidance_id = t_us // GUIDANCE_PERIOD_US
                ay_cmd = _clip(
                    -GUIDANCE_KP_Y * completed.y - GUIDANCE_KD_Y * completed.vy,
                    -HORIZONTAL_ACCEL_LIMIT_MPS2,
                    HORIZONTAL_ACCEL_LIMIT_MPS2,
                )
                az_total = (
                    _clip(
                        -GUIDANCE_KP_Z * (completed.z - 2.0) - GUIDANCE_KD_Z * completed.vz,
                        -VERTICAL_FEEDBACK_LIMIT_MPS2,
                        VERTICAL_FEEDBACK_LIMIT_MPS2,
                    )
                    + GRAVITY_MPS2
                )
                phi_des = _clip(-math.atan2(ay_cmd, az_total), -TILT_LIMIT_RAD, TILT_LIMIT_RAD)
                t_des = _clip(
                    MASS_KG * (-ay_cmd * math.sin(roll_rad) + az_total * math.cos(roll_rad)),
                    0.0,
                    TOTAL_THRUST_LIMIT_N,
                )
                current_guidance_id = guidance_id
                current_guidance_obs_id = completed.observation_id
                worker.record_guidance(
                    t_us=t_us,
                    guidance_id=guidance_id,
                    observation_id=completed.observation_id,
                    desired_roll_rad=phi_des,
                    desired_total_thrust_n=t_des,
                )

            # 6. Scalar attitude release (4 ms) — inherits current guidance lineage
            if t_us % ATTITUDE_PERIOD_US == 0:
                command_id = t_us // ATTITUDE_PERIOD_US
                tau_x = -ROLL_KP_NM * math.sin(roll_rad - phi_des) - ROLL_KD_NMS * wx
                raw_plus = t_des / 4.0 + tau_x / (4.0 * PROJECTED_LEVER_M)
                raw_minus = t_des / 4.0 - tau_x / (4.0 * PROJECTED_LEVER_M)
                u_plus = _clip(raw_plus, THRUST_MIN_N, THRUST_MAX_PER_ROTOR_N)
                u_minus = _clip(raw_minus, THRUST_MIN_N, THRUST_MAX_PER_ROTOR_N)
                saturated = (u_plus != raw_plus) or (u_minus != raw_minus)
                applied_command_id = command_id
                applied_observation_id = current_guidance_obs_id
                worker.record_command(
                    t_us=t_us,
                    command_id=command_id,
                    guidance_id=current_guidance_id,
                    observation_id=current_guidance_obs_id,
                    command_plus_n=u_plus,
                    command_minus_n=u_minus,
                    saturated=saturated,
                )

            # 7. Advance motor lag once per physics interval and compute interval-average wrench
            f_plus, f_plus_avg = advance_motor(f_plus, u_plus, dt_s, MOTOR_TAU_S)
            f_minus, f_minus_avg = advance_motor(f_minus, u_minus, dt_s, MOTOR_TAU_S)
            thrust_avg = 2.0 * (f_plus_avg + f_minus_avg)
            torque_avg = 2.0 * PROJECTED_LEVER_M * (f_plus_avg - f_minus_avg)

            t_mid_s = (t_us + dt_us // 2) / 1_000_000.0
            a_y_mid = gust_accel_mps2(t_mid_s)

            ctx.write_component(
                "drone.ext_ctrl",
                np.array([thrust_avg, torque_avg], dtype=np.float64),
            )
            ctx.write_component(
                "drone.gust_acc",
                np.array([a_y_mid], dtype=np.float64),
            )
            pending_interval = (
                k,
                f_plus,
                f_minus,
                u_plus,
                u_minus,
                applied_command_id,
                applied_observation_id,
            )
        except Exception as exc:
            fatal_error = f"pre_step[{tick}]: {type(exc).__name__}: {exc}"

    def post_step(tick: int, ctx: el.StepContext) -> None:
        nonlocal pending_interval, fatal_error
        if fatal_error is not None:
            return
        try:
            k = int(tick)
            if pending_interval is None or pending_interval[0] != k:
                raise RuntimeError(
                    f"post_step[{k}] without matching pre_step (pending={pending_interval})"
                )
            _, fp, fm, up, um, app_cmd_id, app_obs_id = pending_interval
            pending_interval = None

            pos, vel = _read_native_state(ctx)
            qx, qy, qz, qw, x_m, y_m, z_m = (float(v) for v in pos)
            wx, wy, wz, vx_mps, vy_mps, vz_mps = (float(v) for v in vel)
            roll_rad = 2.0 * math.atan2(qx, qw)
            step = k + 1
            t_us = step * dt_us
            clearance_m = BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M - abs(y_m)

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
                    fp,
                    fm,
                    up,
                    um,
                    app_cmd_id,
                    app_obs_id,
                    clearance_m,
                )
            )
        except Exception as exc:
            fatal_error = f"post_step[{tick}]: {type(exc).__name__}: {exc}"

    try:
        world, system = build_hover_world(dt_us=dt_us)
        effective_db_path = db_path if managed_by_mc else (db_path or (run_root / "db"))
        _run_world_with_runtime_setup(
            world,
            system,
            dt_us=dt_us,
            max_ticks=max_ticks,
            pre_step=pre_step,
            post_step=post_step,
            is_canceled=lambda: fatal_error is not None,
            db_path=effective_db_path,
            managed_by_mc=managed_by_mc,
        )
        if fatal_error is None:
            worker.finish_horizon(HORIZON_US)
    except Exception as exc:
        if fatal_error is None:
            fatal_error = f"runtime: {type(exc).__name__}: {exc}"

    # Write case.json, trace.csv, events.jsonl atomically and hash actual bytes on disk.
    case_path = margin_dir / "case.json"
    trace_path = margin_dir / "trace.csv"
    events_path = margin_dir / "events.jsonl"
    summary_path = margin_dir / "summary.json"

    case_sha256: str | None = None
    trace_sha256: str | None = None
    events_sha256: str | None = None

    try:
        _atomic_write_json(case_path, case)
        case_sha256 = sha256_file(case_path)
    except Exception as exc:
        if fatal_error is None:
            fatal_error = f"write case.json: {type(exc).__name__}: {exc}"

    try:
        _atomic_write_trace_csv(trace_path, rows)
        trace_sha256 = sha256_file(trace_path)
    except Exception as exc:
        if fatal_error is None:
            fatal_error = f"write trace.csv: {type(exc).__name__}: {exc}"

    try:
        _atomic_write_events_jsonl(events_path, worker.events)
        events_sha256 = sha256_file(events_path)
    except Exception as exc:
        if fatal_error is None:
            fatal_error = f"write events.jsonl: {type(exc).__name__}: {exc}"

    # Authoritatively validate & score from disk via margin.analysis (single source of truth).
    if fatal_error is not None or (
        case_sha256 is None or trace_sha256 is None or events_sha256 is None
    ):
        err_msg = fatal_error or "missing required artifact SHA-256 digest"
        summary = build_invalid_summary(
            run_id=case["run_id"],
            case_id=case["case_id"],
            role=case["role"],
            error=err_msg,
            source=source_record,
            environment=env_record,
            counts=worker.counts(state_rows=len(rows)),
            files={
                "case_sha256": case_sha256,
                "trace_sha256": trace_sha256,
                "events_sha256": events_sha256,
            },
        )
    else:
        summary = validate_and_score_run_dir(
            run_root,
            check_hashes=False,
            source=source_record,
            environment=env_record,
        )

    # Write summary.json LAST atomically
    _atomic_write_json(summary_path, summary)
    return summary


def _validate_cli_path(path: Path, label: str) -> Path:
    raw = str(path)
    if "\x00" in raw or ".." in path.parts:
        raise CaseValidationError(f"path traversal is not permitted in {label}: {path}")
    return path.resolve()


def _validate_out_path(out_path: Path) -> Path:
    return _validate_cli_path(out_path, "--out")


def _ensure_within_dir(base_dir: Path, rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path:
        raise CaseValidationError(f"invalid relative path {rel_path!r}")
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts:
        raise CaseValidationError(f"path escapes source root: {rel_path!r}")
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / p).resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise CaseValidationError(f"path {rel_path!r} escapes {resolved_base}") from exc
    return resolved_target


def cli_run(args: Namespace) -> int:
    """Implementation of `margin run --duration-ms <ms> --out <dir> [--dt-us <us>]`."""
    try:
        ensure_cranelift_backend()
        env_record = collect_environment(REPO_ROOT, strict_pin=True)
        source_record = git_source_identity(REPO_ROOT)

        duration_ms = args.duration_ms
        dt_us = args.dt_us
        if isinstance(duration_ms, bool) or not isinstance(duration_ms, int):
            raise CaseValidationError(f"--duration-ms must be an integer, got {duration_ms!r}")
        duration_us = duration_ms * 1000
        if (
            duration_us < MIN_DURATION_US
            or duration_us > MAX_DURATION_US
            or duration_us % DURATION_STEP_US != 0
        ):
            raise CaseValidationError(
                f"--duration-ms must be in 0..800 (step 10), got {duration_ms}"
            )
        if dt_us not in VALID_DT_US:
            raise CaseValidationError(f"--dt-us must be one of {VALID_DT_US}, got {dt_us}")

        out_dir = _validate_out_path(Path(args.out))
        if out_dir.exists() and not out_dir.is_dir():
            raise OverwriteRefusedError(f"output path exists and is not a directory: {out_dir}")
        manifest_path = out_dir / "incident_manifest.json"
        if manifest_path.exists():
            raise OverwriteRefusedError(
                f"refusing to overwrite existing completed output directory: {out_dir}"
            )

        roles = ("nominal", "candidate") if duration_ms == 0 else ("reference", "candidate", "repair")
        for role in roles:
            _check_run_root_not_completed(out_dir / role)

        cases = {
            role: make_case_dict(role=role, duration_us=duration_us, physics_dt_us=dt_us)
            for role in roles
        }
    except (CaseValidationError, IncompatibleRuntimeError, OverwriteRefusedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCOMPATIBLE

    out_dir.mkdir(parents=True, exist_ok=True)
    branch_records: dict[str, Any] = {}
    all_valid = True

    for role, case in cases.items():
        branch_dir = out_dir / role
        t0 = time.perf_counter()
        summary = evaluate_case(case, branch_dir)
        wall_s = time.perf_counter() - t0
        branch_valid = bool(summary["complete"] and summary["valid"])
        if not branch_valid:
            all_valid = False

        clearance_m = (
            summary["metrics"]["clearance_m"] if summary["metrics"] is not None else None
        )
        branch_records[role] = {
            "run_id": summary["run_id"],
            "policy": case["policy"],
            "dir": role,
            "summary_path": f"{role}/margin/summary.json",
            "complete": summary["complete"],
            "valid": summary["valid"],
            "pass": summary["pass"],
            "overall": summary["overall"],
            "clearance_m": clearance_m,
            "wall_s": round(wall_s, 4),
            "error": summary["error"],
        }
        clearance_str = (
            f"{clearance_m * 1000.0:+.3f} mm" if clearance_m is not None else "N/A"
        )
        print(
            f"[{role:9s}] policy={case['policy']:6s} overall={summary['overall']:12s} "
            f"clearance={clearance_str:>12s} wall={wall_s:.2f}s"
        )

    ref_role = "nominal" if duration_ms == 0 else "reference"
    pair_info = classify_pair(out_dir / ref_role, out_dir / "candidate")
    repeat_info = (
        check_repeatability(out_dir / "reference", out_dir / "repair")
        if "repair" in cases
        else None
    )

    manifest: dict[str, Any] = {
        "schema": INCIDENT_MANIFEST_SCHEMA_ID,
        "case_id": f"d{duration_ms:04d}",
        "onset_us": ONSET_US,
        "duration_us": duration_us,
        "physics_dt_us": dt_us,
        "evidence_mode": EVIDENCE_MODE,
        "all_valid": all_valid,
        "pair_classification": pair_info["classification"],
        "repeatability": repeat_info,
        "source": source_record,
        "environment": env_record,
        "branches": branch_records,
    }
    _atomic_write_json(manifest_path, manifest)

    return EXIT_OK if all_valid else EXIT_INVALID


def validate_regression_case_dict(obj: Any) -> dict[str, Any]:
    """Validate an accepted regression JSON object against the frozen margin.recovery.regression.v2 contract."""
    if not isinstance(obj, dict):
        raise CaseValidationError("regression case must be a JSON object")

    expected_top_keys = {
        "schema",
        "case_id",
        "evidence_mode",
        "experiment",
        "policies",
        "thresholds_and_guards",
        "expected",
        "origin",
        "reproduction",
    }
    actual_top_keys = set(obj.keys())
    if actual_top_keys != expected_top_keys:
        missing = sorted(expected_top_keys - actual_top_keys)
        extra = sorted(actual_top_keys - expected_top_keys)
        raise CaseValidationError(
            f"regression case keys mismatch: missing={missing}, extra={extra}"
        )

    if obj["schema"] != REGRESSION_SCHEMA_ID:
        raise CaseValidationError(
            f"invalid regression schema {obj['schema']!r}, expected {REGRESSION_SCHEMA_ID!r}"
        )

    if obj["evidence_mode"] != EVIDENCE_MODE:
        raise CaseValidationError(
            f"evidence_mode must be {EVIDENCE_MODE!r}, got {obj['evidence_mode']!r}"
        )

    exp = obj["experiment"]
    if not isinstance(exp, dict):
        raise CaseValidationError("experiment must be a JSON object")
    expected_exp_keys = {"onset_us", "duration_us", "physics_dt_us", "model"}
    if set(exp.keys()) != expected_exp_keys:
        missing = sorted(expected_exp_keys - set(exp.keys()))
        extra = sorted(set(exp.keys()) - expected_exp_keys)
        raise CaseValidationError(
            f"experiment keys mismatch: missing={missing}, extra={extra}"
        )

    onset_us = exp["onset_us"]
    if not _is_strict_int(onset_us) or onset_us != ONSET_US:
        raise CaseValidationError(f"experiment.onset_us must be {ONSET_US}, got {onset_us!r}")

    duration_us = exp["duration_us"]
    if (
        not _is_strict_int(duration_us)
        or duration_us < MIN_DURATION_US
        or duration_us > MAX_DURATION_US
        or duration_us % DURATION_STEP_US != 0
    ):
        raise CaseValidationError(
            f"experiment.duration_us must be integer in {MIN_DURATION_US}..{MAX_DURATION_US} "
            f"step {DURATION_STEP_US}, got {duration_us!r}"
        )

    expected_case_id = f"d{duration_us // 1000:04d}"
    if not isinstance(obj["case_id"], str) or obj["case_id"] != expected_case_id:
        raise CaseValidationError(
            f"case_id {obj['case_id']!r} does not match duration_us={duration_us} ({expected_case_id!r})"
        )

    physics_dt_us = exp["physics_dt_us"]
    if not _is_strict_int(physics_dt_us) or physics_dt_us not in VALID_DT_US:
        raise CaseValidationError(
            f"experiment.physics_dt_us must be one of {VALID_DT_US}, got {physics_dt_us!r}"
        )

    if not _exact_equal_json_value(exp["model"], MODEL_CONSTANTS):
        raise CaseValidationError("experiment.model does not match frozen MODEL_CONSTANTS")

    policies = obj["policies"]
    if not isinstance(policies, dict) or set(policies.keys()) != set(_FROZEN_REGRESSION_POLICIES.keys()):
        raise CaseValidationError(
            f"policies must have exact keys {sorted(_FROZEN_REGRESSION_POLICIES.keys())}"
        )
    for role, expected_policy in _FROZEN_REGRESSION_POLICIES.items():
        if not isinstance(policies[role], str) or policies[role] != expected_policy:
            raise CaseValidationError(
                f"policies.{role} must be {expected_policy!r}, got {policies[role]!r}"
            )

    thresholds = obj["thresholds_and_guards"]
    if not isinstance(thresholds, dict) or not _exact_equal_json_value(
        thresholds, _FROZEN_THRESHOLDS_AND_GUARDS
    ):
        raise CaseValidationError(
            "thresholds_and_guards does not match frozen MARGIN v2 guards and tolerances"
        )

    expected = obj["expected"]
    if not isinstance(expected, dict):
        raise CaseValidationError("expected must be a JSON object")
    expected_outcome_keys = {"reference", "candidate_clearance", "repair", "pair_classification"}
    if set(expected.keys()) != expected_outcome_keys:
        missing = sorted(expected_outcome_keys - set(expected.keys()))
        extra = sorted(set(expected.keys()) - expected_outcome_keys)
        raise CaseValidationError(
            f"expected keys mismatch: missing={missing}, extra={extra}"
        )
    for key in ("reference", "candidate_clearance", "repair"):
        if not isinstance(expected[key], str) or expected[key] not in _EXPECTED_VERDICTS:
            raise CaseValidationError(
                f"expected.{key} must be one of {_EXPECTED_VERDICTS}, got {expected[key]!r}"
            )
    if (
        not isinstance(expected["pair_classification"], str)
        or expected["pair_classification"] not in _EXPECTED_PAIR_CLASSIFICATIONS
    ):
        raise CaseValidationError(
            f"expected.pair_classification must be one of {_EXPECTED_PAIR_CLASSIFICATIONS}, "
            f"got {expected['pair_classification']!r}"
        )

    origin = obj["origin"]
    if not isinstance(origin, dict):
        raise CaseValidationError("origin must be a JSON object")
    expected_origin_keys = {
        "source",
        "environment",
        "summary_hashes",
        "artifact_hashes",
        "measured",
    }
    if set(origin.keys()) != expected_origin_keys:
        missing = sorted(expected_origin_keys - set(origin.keys()))
        extra = sorted(set(origin.keys()) - expected_origin_keys)
        raise CaseValidationError(
            f"origin keys mismatch: missing={missing}, extra={extra}"
        )

    src_err = _validate_source_record(origin["source"])
    if src_err is not None:
        raise CaseValidationError(f"origin.{src_err}")

    env_err = _validate_environment_record(origin["environment"])
    if env_err is not None:
        raise CaseValidationError(f"origin.{env_err}")

    summary_hashes = origin["summary_hashes"]
    if not isinstance(summary_hashes, dict) or set(summary_hashes.keys()) != set(_REGRESSION_ROLES):
        raise CaseValidationError(
            f"origin.summary_hashes must have exact keys {list(_REGRESSION_ROLES)}"
        )
    for role in _REGRESSION_ROLES:
        digest = summary_hashes[role]
        if not isinstance(digest, str) or not _HEX64_RE.match(digest):
            raise CaseValidationError(f"invalid origin.summary_hashes.{role}: {digest!r}")

    artifact_hashes = origin["artifact_hashes"]
    if not isinstance(artifact_hashes, dict) or set(artifact_hashes.keys()) != set(_REGRESSION_ROLES):
        raise CaseValidationError(
            f"origin.artifact_hashes must have exact keys {list(_REGRESSION_ROLES)}"
        )
    expected_file_keys = {"case_sha256", "trace_sha256", "events_sha256"}
    for role in _REGRESSION_ROLES:
        fdict = artifact_hashes[role]
        if not isinstance(fdict, dict) or set(fdict.keys()) != expected_file_keys:
            raise CaseValidationError(
                f"origin.artifact_hashes.{role} must have exact keys {sorted(expected_file_keys)}"
            )
        for fkey in expected_file_keys:
            digest = fdict[fkey]
            if not isinstance(digest, str) or not _HEX64_RE.match(digest):
                raise CaseValidationError(
                    f"invalid origin.artifact_hashes.{role}.{fkey}: {digest!r}"
                )

    measured = origin["measured"]
    if not isinstance(measured, dict):
        raise CaseValidationError("origin.measured must be a JSON object")
    expected_measured_keys = {
        "reference_clearance_m",
        "candidate_clearance_m",
        "repair_clearance_m",
        "max_guidance_age_us",
        "first_clearance_crossing_us",
        "clearance_min_t_us",
        "repeatability_max_pos_diff_m",
        "minimum_witness_duration_us",
    }
    if set(measured.keys()) != expected_measured_keys:
        missing = sorted(expected_measured_keys - set(measured.keys()))
        extra = sorted(set(measured.keys()) - expected_measured_keys)
        raise CaseValidationError(
            f"origin.measured keys mismatch: missing={missing}, extra={extra}"
        )
    for float_key in (
        "reference_clearance_m",
        "candidate_clearance_m",
        "repair_clearance_m",
        "repeatability_max_pos_diff_m",
    ):
        if not _is_finite_number(measured[float_key]):
            raise CaseValidationError(
                f"origin.measured.{float_key} must be a finite number, got {measured[float_key]!r}"
            )
    if float(measured["repeatability_max_pos_diff_m"]) < 0.0:
        raise CaseValidationError("origin.measured.repeatability_max_pos_diff_m must be >= 0")

    for int_key in ("max_guidance_age_us", "clearance_min_t_us"):
        ival = measured[int_key]
        if not _is_strict_int(ival) or ival < 0 or ival > HORIZON_US:
            raise CaseValidationError(
                f"origin.measured.{int_key} must be int in 0..{HORIZON_US}, got {ival!r}"
            )

    fcc = measured["first_clearance_crossing_us"]
    if fcc is not None and (not _is_strict_int(fcc) or fcc < 0 or fcc > HORIZON_US):
        raise CaseValidationError(
            f"origin.measured.first_clearance_crossing_us must be null or int in 0..{HORIZON_US}, got {fcc!r}"
        )

    min_wit = measured["minimum_witness_duration_us"]
    if min_wit is not None and (
        not _is_strict_int(min_wit)
        or min_wit < MIN_DURATION_US
        or min_wit > HEADLINE_DURATION_US
        or min_wit % DURATION_STEP_US != 0
    ):
        raise CaseValidationError(
            f"origin.measured.minimum_witness_duration_us must be null or int in "
            f"0..{HEADLINE_DURATION_US} step {DURATION_STEP_US}, got {min_wit!r}"
        )

    repro = obj["reproduction"]
    if not isinstance(repro, dict):
        raise CaseValidationError("reproduction must be a JSON object")
    expected_repro_keys = {"setup", "verify", "replay", "report"}
    if set(repro.keys()) != expected_repro_keys:
        missing = sorted(expected_repro_keys - set(repro.keys()))
        extra = sorted(set(repro.keys()) - expected_repro_keys)
        raise CaseValidationError(
            f"reproduction keys mismatch: missing={missing}, extra={extra}"
        )
    for rkey in expected_repro_keys:
        if not isinstance(repro[rkey], str) or not repro[rkey].strip():
            raise CaseValidationError(
                f"reproduction.{rkey} must be a non-empty string, got {repro[rkey]!r}"
            )

    return obj


def generate_accepted_regression_case(
    source_dir: Path,
    out_path: Path | None = None,
    *,
    require_clean: bool = False,
) -> dict[str, Any]:
    """Generate a portable margin.recovery.regression.v2 JSON strictly from a validated headline 500 ms trio."""
    source_root = _validate_cli_path(Path(source_dir), "source_dir")
    if not source_root.is_dir():
        raise CaseValidationError(f"source directory not found: {source_root}")

    scan_summary_path = source_root / "scan_summary.json"
    minimum_witness_duration_us: int | None = None

    if scan_summary_path.is_file():
        try:
            scan_summary = load_strict_json(scan_summary_path)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise CaseValidationError(f"failed to parse {scan_summary_path}: {exc}") from exc
        if not isinstance(scan_summary, dict):
            raise CaseValidationError("scan_summary.json must be a JSON object")
        if scan_summary.get("schema") != "margin.recovery.scan.v2":
            raise CaseValidationError(
                f"unexpected scan_summary.json schema: {scan_summary.get('schema')!r}"
            )
        if scan_summary.get("evidence_mode") != EVIDENCE_MODE:
            raise CaseValidationError(
                f"scan_summary.json evidence_mode must be {EVIDENCE_MODE!r}, "
                f"got {scan_summary.get('evidence_mode')!r}"
            )

        pairs = scan_summary.get("pairs")
        if not isinstance(pairs, list):
            raise CaseValidationError("scan_summary.json missing pairs list")
        headline_pair = next(
            (
                p
                for p in pairs
                if isinstance(p, dict)
                and p.get("case_id") == HEADLINE_CASE_ID
                and p.get("duration_us") == HEADLINE_DURATION_US
            ),
            None,
        )
        if headline_pair is None:
            raise CaseValidationError(
                f"scan_summary.json missing headline {HEADLINE_CASE_ID} pair"
            )
        ref_dir = _ensure_within_dir(source_root, str(headline_pair.get("reference_run_dir", "")))
        cand_dir = _ensure_within_dir(source_root, str(headline_pair.get("candidate_run_dir", "")))

        repair_entry = scan_summary.get("repair")
        if not isinstance(repair_entry, dict) or not isinstance(repair_entry.get("run_dir"), str):
            raise CaseValidationError("scan_summary.json missing valid repair entry")
        rep_dir = _ensure_within_dir(source_root, repair_entry["run_dir"])

        min_entry = scan_summary.get("minimum")
        if not isinstance(min_entry, dict):
            raise CaseValidationError("scan_summary.json missing minimum witness object")
        if min_entry.get("status") != "CONFIRMED":
            raise CaseValidationError(
                f"cannot generate accepted regression case from non-CONFIRMED scan minimum: "
                f"status={min_entry.get('status')!r}"
            )
        if min_entry.get("unresolved_duration_us") != []:
            raise CaseValidationError(
                f"scan minimum reports unresolved durations: {min_entry.get('unresolved_duration_us')!r}"
            )
        if (
            min_entry.get("onset_us") != ONSET_US
            or min_entry.get("range_us") != [MIN_DURATION_US, HEADLINE_DURATION_US]
            or min_entry.get("step_us") != DURATION_STEP_US
        ):
            raise CaseValidationError("scan minimum grid metadata disagrees with frozen contract")
        min_dur = min_entry.get("duration_us")
        if (
            not _is_strict_int(min_dur)
            or min_dur < MIN_DURATION_US
            or min_dur > HEADLINE_DURATION_US
            or min_dur % DURATION_STEP_US != 0
        ):
            raise CaseValidationError(f"invalid scan minimum duration_us: {min_dur!r}")
        minimum_witness_duration_us = int(min_dur)
    elif all((source_root / r / "margin" / "summary.json").is_file() for r in _REGRESSION_ROLES):
        ref_dir = source_root / "reference"
        cand_dir = source_root / "candidate"
        rep_dir = source_root / "repair"
    else:
        raise CaseValidationError(
            f"cannot locate validated headline {HEADLINE_CASE_ID} trio under {source_root}"
        )

    branch_dirs = {"reference": ref_dir, "candidate": cand_dir, "repair": rep_dir}
    summaries: dict[str, dict[str, Any]] = {}
    summary_hashes: dict[str, str] = {}

    for role, bdir in branch_dirs.items():
        summ = validate_and_score_run_dir(bdir, check_hashes=True)
        if not (summ["complete"] and summ["valid"]):
            raise CaseValidationError(
                f"origin {role} branch at {bdir.name} is invalid: {summ['error']}"
            )
        case_path = bdir / "margin" / "case.json"
        try:
            case_obj = load_strict_json(case_path)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise CaseValidationError(f"failed loading {role} case.json: {exc}") from exc
        validate_case_dict(case_obj)
        if (
            case_obj["case_id"] != HEADLINE_CASE_ID
            or case_obj["onset_us"] != ONSET_US
            or case_obj["duration_us"] != HEADLINE_DURATION_US
            or case_obj["physics_dt_us"] != 2000
            or case_obj["role"] != role
            or case_obj["policy"] != _FROZEN_REGRESSION_POLICIES[role]
        ):
            raise CaseValidationError(
                f"origin {role} branch does not match frozen headline 500 ms / 2 ms {role} contract"
            )
        summaries[role] = summ
        summary_hashes[role] = sha256_file(bdir / "margin" / "summary.json")

    ref_summary = summaries["reference"]
    cand_summary = summaries["candidate"]
    rep_summary = summaries["repair"]

    if not (ref_summary["source"] == cand_summary["source"] == rep_summary["source"]):
        raise CaseValidationError(
            "origin headline trio branches do not share identical source revision"
        )
    if not (
        ref_summary["environment"] == cand_summary["environment"] == rep_summary["environment"]
    ):
        raise CaseValidationError(
            "origin headline trio branches do not share identical environment identity"
        )

    if require_clean:
        if (
            ref_summary["source"]["dirty"] is not False
            or ref_summary["source"]["implementation_commit"] == "uncommitted"
        ):
            raise CaseValidationError(
                f"release regression case requires clean committed source, got {ref_summary['source']!r}"
            )

    pair_info = classify_pair(ref_dir, cand_dir)
    if not (pair_info["valid"] and pair_info["compatible"]):
        raise CaseValidationError(
            f"origin headline pair is {pair_info['classification']}: {pair_info['reason']}"
        )
    if (
        ref_summary["overall"] != "PASS"
        or cand_summary["requirements"]["clearance"]["verdict"] != "FAIL"
        or rep_summary["overall"] != "PASS"
        or pair_info["classification"] != "CLEARANCE_REGRESSION"
    ):
        raise CaseValidationError(
            "origin headline trio does not reproduce expected CLEARANCE_REGRESSION with PASS repair: "
            f"ref={ref_summary['overall']}, "
            f"cand_clearance={cand_summary['requirements']['clearance']['verdict']}, "
            f"repair={rep_summary['overall']}, pair={pair_info['classification']}"
        )

    rep_check = check_repeatability(ref_dir, rep_dir)
    if not (rep_check["passed"] and rep_check["distinct_run_id"]):
        raise CaseValidationError(
            f"origin headline repair repeatability failed: {rep_check['reason']}"
        )

    payload: dict[str, Any] = {
        "schema": REGRESSION_SCHEMA_ID,
        "case_id": HEADLINE_CASE_ID,
        "evidence_mode": EVIDENCE_MODE,
        "experiment": {
            "onset_us": ONSET_US,
            "duration_us": HEADLINE_DURATION_US,
            "physics_dt_us": 2000,
            "model": copy.deepcopy(MODEL_CONSTANTS),
        },
        "policies": dict(_FROZEN_REGRESSION_POLICIES),
        "thresholds_and_guards": dict(_FROZEN_THRESHOLDS_AND_GUARDS),
        "expected": {
            "reference": ref_summary["overall"],
            "candidate_clearance": cand_summary["requirements"]["clearance"]["verdict"],
            "repair": rep_summary["overall"],
            "pair_classification": pair_info["classification"],
        },
        "origin": {
            "source": copy.deepcopy(ref_summary["source"]),
            "environment": copy.deepcopy(ref_summary["environment"]),
            "summary_hashes": summary_hashes,
            "artifact_hashes": {
                role: dict(summaries[role]["files"]) for role in _REGRESSION_ROLES
            },
            "measured": {
                "reference_clearance_m": float(ref_summary["metrics"]["clearance_m"]),
                "candidate_clearance_m": float(cand_summary["metrics"]["clearance_m"]),
                "repair_clearance_m": float(rep_summary["metrics"]["clearance_m"]),
                "max_guidance_age_us": int(cand_summary["metrics"]["max_guidance_age_us"]),
                "first_clearance_crossing_us": cand_summary["metrics"][
                    "first_clearance_crossing_us"
                ],
                "clearance_min_t_us": int(cand_summary["metrics"]["clearance_min_t_us"]),
                "repeatability_max_pos_diff_m": float(rep_check["max_pos_diff_m"]),
                "minimum_witness_duration_us": minimum_witness_duration_us,
            },
        },
        "reproduction": {
            "setup": "uv sync --locked",
            "verify": "uv run margin verify cases/recovery-window.json --out out/verify",
            "replay": "uv run margin replay out/scan --duration-ms 500",
            "report": "uv run margin report out/scan --serve",
        },
    }

    validate_regression_case_dict(payload)

    if out_path is not None:
        dest = _validate_cli_path(Path(out_path), "out_path")
        if dest.exists() and dest.is_dir():
            raise CaseValidationError(f"out_path is a directory, expected file path: {dest}")
        _atomic_write_json(dest, payload)

    return payload


def run_verify(
    case_file: Path,
    out_dir: Path,
    *,
    verbose: bool = True,
) -> tuple[dict[str, Any], int]:
    """Execute fresh reference, candidate, and repair runs for a regression case and verify expectations.

    Never mutates `case_file`. Returns `(verify_result, exit_code)` where exit_code is:
    - 0: valid execution matching all expected outcomes
    - 1: valid execution with changed physical outcome
    - 2: invalid execution, incomparable branch group, or repeatability failure
    Raises CaseValidationError / IncompatibleRuntimeError / OverwriteRefusedError for exit code 3.
    """
    ensure_cranelift_backend()
    env_record = collect_environment(REPO_ROOT, strict_pin=True)
    source_record = git_source_identity(REPO_ROOT)

    case_path = _validate_cli_path(Path(case_file), "case_file")
    if not case_path.is_file():
        raise CaseValidationError(f"regression case file not found: {case_path}")

    out_resolved = _validate_cli_path(Path(out_dir), "--out")
    if out_resolved.exists() and not out_resolved.is_dir():
        raise OverwriteRefusedError(f"output path exists and is not a directory: {out_resolved}")
    result_path = out_resolved / "verify_result.json"
    if result_path.exists():
        raise OverwriteRefusedError(
            f"refusing to overwrite existing verification result at {result_path}"
        )
    for role in _REGRESSION_ROLES:
        branch_dir = out_resolved / role
        _check_run_root_not_completed(branch_dir)
        if branch_dir.exists() and (not branch_dir.is_dir() or any(branch_dir.iterdir())):
            raise OverwriteRefusedError(
                f"refusing to overwrite existing verification branch directory: {branch_dir}"
            )

    try:
        raw_regression = load_strict_json(case_path)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise CaseValidationError(f"failed to parse regression case {case_path}: {exc}") from exc
    regression = validate_regression_case_dict(raw_regression)
    case_file_sha256 = sha256_file(case_path)

    exp = regression["experiment"]
    onset_us = int(exp["onset_us"])
    duration_us = int(exp["duration_us"])
    dt_us = int(exp["physics_dt_us"])
    policies = regression["policies"]
    expected = regression["expected"]

    cases = {
        role: make_case_dict(
            role=role,
            duration_us=duration_us,
            physics_dt_us=dt_us,
            policy=policies[role],
            attempt=0,
            onset_us=onset_us,
        )
        for role in _REGRESSION_ROLES
    }

    out_resolved.mkdir(parents=True, exist_ok=True)
    eval_valid: dict[str, bool] = {}
    eval_errors: dict[str, str | None] = {}
    wall_by_role: dict[str, float] = {}

    for role in _REGRESSION_ROLES:
        case = cases[role]
        branch_dir = out_resolved / role
        t0 = time.perf_counter()
        try:
            ret_summary = evaluate_case(case, branch_dir)
        except (CaseValidationError, IncompatibleRuntimeError, OverwriteRefusedError):
            raise
        except Exception as exc:
            ret_summary = build_invalid_summary(
                run_id=case["run_id"],
                case_id=case["case_id"],
                role=role,
                error=f"branch execution error: {type(exc).__name__}: {exc}",
                source=source_record,
                environment=env_record,
            )
        wall_s = time.perf_counter() - t0
        wall_by_role[role] = round(wall_s, 4)
        ret_valid = bool(
            isinstance(ret_summary, dict)
            and ret_summary.get("complete") is True
            and ret_summary.get("valid") is True
        )
        eval_valid[role] = ret_valid
        eval_errors[role] = (
            str(ret_summary["error"])
            if isinstance(ret_summary, dict) and ret_summary.get("error") is not None
            else (None if ret_valid else "evaluate_case returned incomplete or invalid summary")
        )

    revalidated = {
        role: validate_and_score_run_dir(out_resolved / role, check_hashes=True)
        for role in _REGRESSION_ROLES
    }
    ref_summary = revalidated["reference"]
    cand_summary = revalidated["candidate"]
    rep_summary = revalidated["repair"]

    pair_info = classify_pair(out_resolved / "reference", out_resolved / "candidate")
    rep_check = check_repeatability(out_resolved / "reference", out_resolved / "repair")

    branch_records: dict[str, Any] = {}
    for role in _REGRESSION_ROLES:
        summ = revalidated[role]
        case = cases[role]
        summary_path = out_resolved / role / "margin" / "summary.json"
        summary_hash = sha256_file(summary_path) if summary_path.is_file() else None
        clearance_m = (
            float(summ["metrics"]["clearance_m"])
            if isinstance(summ.get("metrics"), dict)
            else None
        )
        branch_valid = bool(eval_valid[role] and summ["complete"] and summ["valid"])
        branch_error = summ["error"] if summ["error"] is not None else eval_errors[role]
        branch_records[role] = {
            "run_id": summ["run_id"],
            "policy": case["policy"],
            "dir": role,
            "summary_path": f"{role}/margin/summary.json",
            "summary_sha256": summary_hash,
            "complete": bool(summ["complete"] and eval_valid[role]),
            "valid": branch_valid,
            "pass": bool(summ["pass"] and branch_valid),
            "overall": summ["overall"] if branch_valid else "INVALID",
            "clearance_m": clearance_m,
            "wall_s": wall_by_role[role],
            "error": branch_error,
        }
        if verbose:
            clr_str = f"{clearance_m * 1000.0:+.3f} mm" if clearance_m is not None else "N/A"
            print(
                f"[verify:{role:9s}] policy={case['policy']:6s} "
                f"overall={branch_records[role]['overall']:12s} "
                f"clearance={clr_str:>12s} wall={wall_by_role[role]:.2f}s"
            )

    all_branches_valid = all(branch_records[role]["valid"] for role in _REGRESSION_ROLES)
    group_identity_consistent = bool(
        ref_summary["source"] == cand_summary["source"] == rep_summary["source"]
        and ref_summary["environment"] == cand_summary["environment"] == rep_summary["environment"]
    )
    pair_valid_and_comparable = bool(
        pair_info["valid"]
        and pair_info["compatible"]
        and pair_info["classification"] not in ("INVALID", "INCOMPARABLE")
    )
    repeat_ok = bool(rep_check["passed"])

    cand_clearance_verdict = (
        cand_summary["requirements"]["clearance"]["verdict"]
        if isinstance(cand_summary.get("requirements"), dict)
        and isinstance(cand_summary["requirements"].get("clearance"), dict)
        else None
    )

    if not (
        all_branches_valid
        and group_identity_consistent
        and pair_valid_and_comparable
        and repeat_ok
    ):
        status = "INVALID"
        exit_code = EXIT_INVALID
        ref_ok = False
        cand_ok = False
        rep_ok = False
        pair_ok = False
        reasons: list[str] = []
        if not all_branches_valid:
            for role in _REGRESSION_ROLES:
                if not branch_records[role]["valid"]:
                    reasons.append(f"{role} invalid: {branch_records[role]['error']}")
        if not group_identity_consistent:
            reasons.append("source or environment identity differs across verification branches")
        if not pair_valid_and_comparable:
            reasons.append(f"pair {pair_info['classification']}: {pair_info['reason']}")
        if not repeat_ok:
            reasons.append(f"repeatability failed: {rep_check['reason']}")
        reason: str | None = "; ".join(reasons) or "invalid verification evidence"
    else:
        ref_ok = ref_summary["overall"] == expected["reference"]
        cand_ok = cand_clearance_verdict == expected["candidate_clearance"]
        rep_ok = rep_summary["overall"] == expected["repair"]
        pair_ok = pair_info["classification"] == expected["pair_classification"]

        if ref_ok and cand_ok and rep_ok and pair_ok:
            status = "MATCHED"
            exit_code = EXIT_OK
            reason = None
        else:
            status = "CHANGED"
            exit_code = EXIT_VERIFY_CHANGED
            mismatches: list[str] = []
            if not ref_ok:
                mismatches.append(
                    f"reference overall={ref_summary['overall']!r} != expected {expected['reference']!r}"
                )
            if not cand_ok:
                mismatches.append(
                    f"candidate clearance={cand_clearance_verdict!r} != expected {expected['candidate_clearance']!r}"
                )
            if not rep_ok:
                mismatches.append(
                    f"repair overall={rep_summary['overall']!r} != expected {expected['repair']!r}"
                )
            if not pair_ok:
                mismatches.append(
                    f"pair classification={pair_info['classification']!r} != expected {expected['pair_classification']!r}"
                )
            reason = "; ".join(mismatches)

    resolved_source = (
        copy.deepcopy(ref_summary["source"])
        if all_branches_valid and group_identity_consistent
        else source_record
    )
    resolved_env = (
        copy.deepcopy(ref_summary["environment"])
        if all_branches_valid and group_identity_consistent
        else env_record
    )

    drift_analysis: dict[str, Any] | None = None
    if pair_valid_and_comparable:
        try:
            drift_analysis = analyze_pair_drift(out_resolved / "reference", out_resolved / "candidate")
        except Exception:
            drift_analysis = None

    verify_result: dict[str, Any] = {
        "schema": VERIFY_RESULT_SCHEMA_ID,
        "status": status,
        "exit_code": exit_code,
        "case_id": regression["case_id"],
        "evidence_mode": EVIDENCE_MODE,
        "case_file_sha256": case_file_sha256,
        "onset_us": onset_us,
        "duration_us": duration_us,
        "physics_dt_us": dt_us,
        "source": resolved_source,
        "environment": resolved_env,
        "origin_source": copy.deepcopy(regression["origin"]["source"]),
        "origin_commit_matches_current": (
            resolved_source["implementation_commit"]
            == regression["origin"]["source"]["implementation_commit"]
        ),
        "expected": copy.deepcopy(expected),
        "actual": {
            "reference": branch_records["reference"]["overall"],
            "candidate_overall": branch_records["candidate"]["overall"],
            "candidate_clearance": cand_clearance_verdict if branch_records["candidate"]["valid"] else None,
            "repair": branch_records["repair"]["overall"],
            "pair_classification": pair_info["classification"],
        },
        "checks": {
            "all_branches_valid": all_branches_valid,
            "group_identity_consistent": group_identity_consistent,
            "pair_valid_and_comparable": pair_valid_and_comparable,
            "repeatability_ok": repeat_ok,
            "reference_matched": ref_ok,
            "candidate_clearance_matched": cand_ok,
            "repair_matched": rep_ok,
            "pair_classification_matched": pair_ok,
        },
        "repeatability": {
            "ok": repeat_ok,
            **rep_check,
        },
        "drift": drift_analysis,
        "branches": branch_records,
        "reason": reason,
    }

    _atomic_write_json(result_path, verify_result)

    if verbose:
        suffix = f" reason={reason}" if reason else ""
        print(
            f"[verify] status={status} exit_code={exit_code} "
            f"pair={pair_info['classification']} repeatability_ok={repeat_ok}{suffix}"
        )

    return verify_result, exit_code


def cli_verify(args: Namespace) -> int:
    """Implementation of `margin verify <case_file> --out <out_dir>`."""
    try:
        _, rc = run_verify(Path(args.case_file), Path(args.out), verbose=True)
        return rc
    except (CaseValidationError, IncompatibleRuntimeError, OverwriteRefusedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCOMPATIBLE
