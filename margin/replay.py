"""Native Elodin v0.22.0 comparison DB exporter, readback verifier, compactor, and Editor launcher."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np

from margin.analysis import (
    DRIFT_THRESHOLD_M,
    _parse_events_jsonl,
    _parse_trace_csv,
    analyze_pair_drift,
    classify_pair,
    load_strict_json,
    reconstruct_queue_depth_series,
    validate_and_score_run_dir,
)
from margin.model import (
    BOUNDARY_HALF_WIDTH_M,
    DURATION_STEP_US,
    EXCLUSION_RADIUS_M,
    HORIZON_US,
    MAX_DURATION_US,
    MIN_DURATION_US,
    ONSET_US,
)
from margin.runtime import (
    REPO_ROOT,
    IncompatibleRuntimeError,
    allocate_port_block,
    ensure_cranelift_backend,
    resolve_tool_binary,
)

EXIT_OK = 0
EXIT_INVALID = 2
EXIT_INCOMPATIBLE = 3

READBACK_FLOAT_TOL = 1e-12
REPLAY_RECEIPT_SCHEMA_ID = "margin.recovery.replay_receipt.v2"

CORRIDOR_STATIC_POSES: dict[str, list[float]] = {
    "corridor.wall_plus_pos": [0.0, 0.0, 0.0, 1.0, 0.0, BOUNDARY_HALF_WIDTH_M, 1.75],
    "corridor.wall_minus_pos": [0.0, 0.0, 0.0, 1.0, 0.0, -BOUNDARY_HALF_WIDTH_M, 1.75],
    "corridor.limit_plus_pos": [
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M,
        1.75,
    ],
    "corridor.limit_minus_pos": [
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        -(BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M),
        1.75,
    ],
}


class ReplayIncompatibleError(RuntimeError):
    """Raised on invalid CLI arguments, path traversal, or incompatible branch configs."""


class ReplayInvalidError(RuntimeError):
    """Raised when source evidence or DB readback verification fails."""


def _validate_safe_path(path: Path, label: str) -> Path:
    raw = str(path)
    if "\x00" in raw or ".." in path.parts:
        raise ReplayIncompatibleError(f"path traversal is not permitted in {label}: {path}")
    return path.resolve()


def _dir_size_stats(path: Path) -> dict[str, int]:
    """Return apparent bytes and real allocated disk bytes (st_blocks * 512) without copying."""
    apparent = 0
    allocated = 0
    file_count = 0
    for item in path.rglob("*"):
        if item.is_file():
            st = item.stat()
            apparent += int(st.st_size)
            allocated += int(getattr(st, "st_blocks", 0) * 512)
            file_count += 1
    return {
        "file_count": file_count,
        "apparent_bytes": apparent,
        "allocated_bytes": allocated,
    }


def _resolve_relative_within(base_dir: Path, rel_path: str) -> Path:
    candidate = (base_dir / rel_path).resolve()
    base_resolved = base_dir.resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ReplayIncompatibleError(
            f"referenced path {rel_path!r} escapes root {base_resolved}"
        ) from exc
    return candidate


def _run_root_from_summary_path(summary_path: Path) -> Path:
    # <run_root>/margin/summary.json -> <run_root>
    if summary_path.name == "summary.json" and summary_path.parent.name == "margin":
        return summary_path.parent.parent
    return summary_path.parent


def resolve_replay_sources(
    source_dir: Path,
    duration_ms: int,
) -> dict[str, Any]:
    """Locate and validate reference/candidate (and optional repair) run roots for a duration."""
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, int):
        raise ReplayIncompatibleError(f"--duration-ms must be an integer, got {duration_ms!r}")
    duration_us = duration_ms * 1000
    if (
        duration_us < MIN_DURATION_US
        or duration_us > MAX_DURATION_US
        or duration_us % DURATION_STEP_US != 0
    ):
        raise ReplayIncompatibleError(
            f"--duration-ms must be in 0..800 (step 10), got {duration_ms}"
        )

    source_root = _validate_safe_path(Path(source_dir), "source_dir")
    if not source_root.is_dir():
        raise ReplayIncompatibleError(f"source directory does not exist: {source_root}")

    case_id = f"d{duration_ms:04d}"
    ref_root: Path | None = None
    cand_root: Path | None = None
    repair_root: Path | None = None

    # Layout 1: `margin run` incident directory (incident_manifest.json)
    incident_manifest_path = source_root / "incident_manifest.json"
    if incident_manifest_path.is_file():
        try:
            manifest = load_strict_json(incident_manifest_path)
        except Exception as exc:
            raise ReplayInvalidError(f"invalid incident_manifest.json: {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("duration_us") != duration_us:
            raise ReplayIncompatibleError(
                f"incident directory {source_root} holds duration_us="
                f"{manifest.get('duration_us') if isinstance(manifest, dict) else None}, "
                f"requested {duration_us} ({case_id})"
            )
        ref_role = "nominal" if duration_ms == 0 else "reference"
        ref_root = source_root / ref_role
        cand_root = source_root / "candidate"
        cand_repair = source_root / "repair"
        if (cand_repair / "margin" / "summary.json").is_file():
            repair_root = cand_repair

    # Layout 1b: `margin scan` authoritative scan_summary.json
    if ref_root is None or cand_root is None:
        scan_summary_path = source_root / "scan_summary.json"
        if scan_summary_path.is_file():
            try:
                scan_obj = load_strict_json(scan_summary_path)
            except Exception as exc:
                raise ReplayInvalidError(f"invalid scan_summary.json: {exc}") from exc
            if isinstance(scan_obj, dict) and isinstance(scan_obj.get("pairs"), list):
                matched_pair = next(
                    (
                        p
                        for p in scan_obj["pairs"]
                        if isinstance(p, dict) and p.get("case_id") == case_id
                    ),
                    None,
                )
                if matched_pair is None:
                    raise ReplayIncompatibleError(
                        f"case {case_id} not found in scan_summary.json at {source_root}"
                    )
                ref_root = _resolve_relative_within(
                    source_root, str(matched_pair["reference_run_dir"])
                )
                cand_root = _resolve_relative_within(
                    source_root, str(matched_pair["candidate_run_dir"])
                )
                rep_info = scan_obj.get("repair")
                if (
                    isinstance(rep_info, dict)
                    and rep_info.get("case_id") == case_id
                    and rep_info.get("run_dir")
                ):
                    cand_rep = _resolve_relative_within(source_root, str(rep_info["run_dir"]))
                    if (cand_rep / "margin" / "summary.json").is_file():
                        repair_root = cand_rep

    # Layout 2: `margin scan` / `margin report` index.json
    if ref_root is None or cand_root is None:
        for index_path in (source_root / "report" / "index.json", source_root / "index.json"):
            if not index_path.is_file():
                continue
            try:
                index_obj = load_strict_json(index_path)
            except Exception as exc:
                raise ReplayInvalidError(f"invalid report index {index_path}: {exc}") from exc
            if not isinstance(index_obj, dict) or not isinstance(index_obj.get("cases"), list):
                continue
            base_dir = index_path.parent
            matched = next(
                (c for c in index_obj["cases"] if isinstance(c, dict) and c.get("case_id") == case_id),
                None,
            )
            if matched is None:
                raise ReplayIncompatibleError(
                    f"case {case_id} not found in report index {index_path}"
                )
            ref_sum = _resolve_relative_within(base_dir, str(matched["reference_summary"]))
            cand_sum = _resolve_relative_within(base_dir, str(matched["candidate_summary"]))
            ref_root = _run_root_from_summary_path(ref_sum)
            cand_root = _run_root_from_summary_path(cand_sum)
            rep_entry = index_obj.get("repair")
            if isinstance(rep_entry, dict) and rep_entry.get("case_id") == case_id:
                rep_sum = _resolve_relative_within(base_dir, str(rep_entry["summary"]))
                repair_root = _run_root_from_summary_path(rep_sum)
            break

    # Layout 3: Fallback scan of `<source_dir>/runs/*/margin/case.json` (+ optional repair/)
    if ref_root is None or cand_root is None:
        candidates_by_role: dict[str, list[tuple[int, Path]]] = {
            "ref": [],
            "cand": [],
            "repair": [],
        }
        search_roots = []
        if (source_root / "runs").is_dir():
            search_roots.extend(sorted((source_root / "runs").iterdir()))
        for direct_name in ("reference", "nominal", "candidate", "repair"):
            p = source_root / direct_name
            if p.is_dir():
                search_roots.append(p)

        seen: set[Path] = set()
        for run_dir in search_roots:
            resolved = run_dir.resolve()
            if resolved in seen or not resolved.is_dir():
                continue
            seen.add(resolved)
            case_file = resolved / "margin" / "case.json"
            if not case_file.is_file():
                continue
            try:
                c = load_strict_json(case_file)
            except Exception:
                continue
            if not isinstance(c, dict) or c.get("case_id") != case_id:
                continue
            dt_pref = 0 if c.get("physics_dt_us") == 2000 else 1
            role = c.get("role")
            if role in ("reference", "nominal"):
                candidates_by_role["ref"].append((dt_pref, resolved))
            elif role == "candidate":
                candidates_by_role["cand"].append((dt_pref, resolved))
            elif role == "repair":
                candidates_by_role["repair"].append((dt_pref, resolved))

        if candidates_by_role["ref"]:
            candidates_by_role["ref"].sort(key=lambda item: (item[0], str(item[1])))
            ref_root = candidates_by_role["ref"][0][1]
        if candidates_by_role["cand"]:
            candidates_by_role["cand"].sort(key=lambda item: (item[0], str(item[1])))
            cand_root = candidates_by_role["cand"][0][1]
        if candidates_by_role["repair"]:
            candidates_by_role["repair"].sort(key=lambda item: (item[0], str(item[1])))
            repair_root = candidates_by_role["repair"][0][1]

    if ref_root is None or cand_root is None:
        raise ReplayIncompatibleError(
            f"could not locate reference and candidate runs for {case_id} under {source_root}"
        )

    # Authoritatively validate both branches and their pair compatibility
    pair_info = classify_pair(ref_root, cand_root)
    if pair_info["classification"] == "INCOMPARABLE":
        raise ReplayIncompatibleError(f"incompatible pair for {case_id}: {pair_info['reason']}")
    if pair_info["classification"] == "INVALID" or not pair_info["valid"]:
        raise ReplayInvalidError(f"invalid source branch for {case_id}: {pair_info['reason']}")

    repair_summary: dict[str, Any] | None = None
    if repair_root is not None:
        repair_summary = validate_and_score_run_dir(repair_root, check_hashes=True)
        if not (repair_summary["complete"] and repair_summary["valid"]):
            raise ReplayInvalidError(
                f"invalid repair branch at {repair_root}: {repair_summary['error']}"
            )
        rep_case = load_strict_json(repair_root / "margin" / "case.json")
        ref_case = load_strict_json(ref_root / "margin" / "case.json")
        if (
            rep_case["duration_us"] != ref_case["duration_us"]
            or rep_case["physics_dt_us"] != ref_case["physics_dt_us"]
            or repair_summary["source"] != pair_info["reference"]["source"]
            or repair_summary["environment"] != pair_info["reference"]["environment"]
        ):
            raise ReplayIncompatibleError(
                f"repair branch at {repair_root} is incompatible with reference branch"
            )

    return {
        "source_root": source_root,
        "case_id": case_id,
        "duration_ms": duration_ms,
        "duration_us": duration_us,
        "physics_dt_us": int(pair_info["physics_dt_us"]),
        "pair_classification": pair_info["classification"],
        "ref_root": ref_root.resolve(),
        "cand_root": cand_root.resolve(),
        "repair_root": repair_root.resolve() if repair_root is not None else None,
        "ref_summary": pair_info["reference"],
        "cand_summary": pair_info["candidate"],
        "repair_summary": repair_summary,
    }


def _load_branch_arrays(run_root: Path) -> dict[str, Any]:
    """Load validated canonical trace arrays, capture timestamps, and summary for one branch."""
    margin_dir = run_root / "margin"
    case = load_strict_json(margin_dir / "case.json")
    summary = load_strict_json(margin_dir / "summary.json")
    rows, trace_err = _parse_trace_csv(margin_dir / "trace.csv")
    if trace_err is not None or rows is None:
        raise ReplayInvalidError(f"failed loading {margin_dir / 'trace.csv'}: {trace_err}")
    events, events_err = _parse_events_jsonl(margin_dir / "events.jsonl")
    if events_err is not None or events is None:
        raise ReplayInvalidError(f"failed loading {margin_dir / 'events.jsonl'}: {events_err}")

    capture_t_by_id: dict[int, int] = {-1: 0}
    for ev in events:
        if ev["kind"] == "capture":
            capture_t_by_id[int(ev["observation_id"])] = int(ev["t_us"])

    n = len(rows)
    timestamps = np.empty(n, dtype=np.int64)
    world_pos = np.empty((n, 7), dtype=np.float64)
    clearance_m = np.empty(n, dtype=np.float64)
    y_m = np.empty(n, dtype=np.float64)
    source_age_ms = np.empty(n, dtype=np.float64)
    applied_obs_id = np.empty(n, dtype=np.int64)

    for idx, row in enumerate(rows):
        t_us = int(row[1])
        obs_id = int(row[21])
        cap_t_us = capture_t_by_id[obs_id]
        timestamps[idx] = t_us
        # SpatialTransform canonical order: (qx, qy, qz, qw, x, y, z)
        world_pos[idx, 0] = row[8]
        world_pos[idx, 1] = row[9]
        world_pos[idx, 2] = row[10]
        world_pos[idx, 3] = row[11]
        world_pos[idx, 4] = row[2]
        world_pos[idx, 5] = row[3]
        world_pos[idx, 6] = row[4]
        y_m[idx] = row[3]
        clearance_m[idx] = row[22]
        applied_obs_id[idx] = obs_id
        source_age_ms[idx] = (t_us - cap_t_us) / 1000.0

    queue_depth_list, peak_queue_depth = reconstruct_queue_depth_series(
        events, timestamps.tolist()
    )
    queue_depth = np.asarray(queue_depth_list, dtype=np.int64)

    return {
        "case": case,
        "summary": summary,
        "timestamps": timestamps,
        "world_pos": world_pos,
        "clearance_m": clearance_m,
        "y_m": y_m,
        "source_age_ms": source_age_ms,
        "applied_obs_id": applied_obs_id,
        "queue_depth": queue_depth,
        "peak_queue_depth": peak_queue_depth,
    }


def _compute_comparison_channels(
    ref_data: dict[str, Any],
    cand_data: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact stored-reference drift channels and first-divergence timestamps."""
    dp = cand_data["world_pos"][:, 4:7] - ref_data["world_pos"][:, 4:7]
    drift_pos_m = np.sqrt(np.sum(dp * dp, axis=1))
    drift_clr_loss_m = ref_data["clearance_m"] - cand_data["clearance_m"]
    ts = ref_data["timestamps"]

    obs_diff_idx = np.flatnonzero(cand_data["applied_obs_id"] != ref_data["applied_obs_id"])
    first_ctrl_div_us = int(ts[int(obs_diff_idx[0])]) if len(obs_diff_idx) > 0 else None
    first_ctrl_div_obs_ref = (
        int(ref_data["applied_obs_id"][int(obs_diff_idx[0])]) if len(obs_diff_idx) > 0 else None
    )
    first_ctrl_div_obs_cand = (
        int(cand_data["applied_obs_id"][int(obs_diff_idx[0])]) if len(obs_diff_idx) > 0 else None
    )

    drift_flag_idx = np.flatnonzero(drift_pos_m >= DRIFT_THRESHOLD_M)
    first_drift_flag_us = int(ts[int(drift_flag_idx[0])]) if len(drift_flag_idx) > 0 else None

    return {
        "drift_pos_m": drift_pos_m,
        "drift_clearance_loss_m": drift_clr_loss_m,
        "cand_queue_depth": cand_data["queue_depth"],
        "first_control_divergence_us": first_ctrl_div_us,
        "first_control_divergence_obs_ref": first_ctrl_div_obs_ref,
        "first_control_divergence_obs_cand": first_ctrl_div_obs_cand,
        "first_drift_flag_us": first_drift_flag_us,
        "max_pos_drift_m": float(np.max(drift_pos_m)),
    }


def _build_milestone_messages(
    *,
    case_id: str,
    onset_us: int,
    duration_us: int,
    ref_summary: dict[str, Any],
    cand_summary: dict[str, Any],
    comparison_channels: dict[str, Any] | None = None,
) -> list[tuple[int, dict[str, Any]]]:
    """Build deterministic sorted (timestamp_us, payload) messages for `margin.event`."""
    items: list[tuple[int, int, dict[str, Any]]] = []
    order = 0

    items.append(
        (
            0,
            order,
            {
                "level": "INFO",
                "case_id": case_id,
                "kind": "mission_start",
                "t_us": 0,
                "message": (
                    f"Mission start t=0.000 s | case={case_id} "
                    f"onset={onset_us / 1e6:.3f} s duration={duration_us / 1e3:.0f} ms"
                ),
            },
        )
    )
    order += 1

    if duration_us > 0:
        items.append(
            (
                onset_us,
                order,
                {
                    "level": "WARN",
                    "case_id": case_id,
                    "kind": "pause_start",
                    "t_us": onset_us,
                    "message": f"Observation worker paused at {onset_us / 1e6:.3f} s (duration {duration_us / 1e3:.0f} ms)",
                },
            )
        )
        order += 1
        resume_us = onset_us + duration_us
        items.append(
            (
                resume_us,
                order,
                {
                    "level": "INFO",
                    "case_id": case_id,
                    "kind": "worker_recovery",
                    "t_us": resume_us,
                    "message": f"Observation worker recovered at {resume_us / 1e6:.3f} s",
                },
            )
        )
        order += 1

    if comparison_channels is not None:
        t_div = comparison_channels.get("first_control_divergence_us")
        if isinstance(t_div, int):
            items.append(
                (
                    t_div,
                    order,
                    {
                        "level": "WARN",
                        "case_id": case_id,
                        "kind": "first_control_divergence",
                        "t_us": t_div,
                        "ref_obs_id": comparison_channels.get("first_control_divergence_obs_ref"),
                        "cand_obs_id": comparison_channels.get("first_control_divergence_obs_cand"),
                        "message": (
                            f"First control divergence at {t_div / 1e6:.3f} s: "
                            f"latest applies obs #{comparison_channels.get('first_control_divergence_obs_ref')} vs "
                            f"FIFO stale obs #{comparison_channels.get('first_control_divergence_obs_cand')}"
                        ),
                    },
                )
            )
            order += 1
        t_flag = comparison_channels.get("first_drift_flag_us")
        if isinstance(t_flag, int):
            items.append(
                (
                    t_flag,
                    order,
                    {
                        "level": "WARN",
                        "case_id": case_id,
                        "kind": "drift_threshold_flagged",
                        "t_us": t_flag,
                        "threshold_m": DRIFT_THRESHOLD_M,
                        "message": (
                            f"DRIFT FLAGGED at {t_flag / 1e6:.3f} s: "
                            f"||p_cand - p_ref|| >= {DRIFT_THRESHOLD_M * 1000.0:.0f} mm "
                            f"(peak {comparison_channels['max_pos_drift_m'] * 1000.0:.1f} mm)"
                        ),
                    },
                )
            )
            order += 1

    ref_metrics = ref_summary["metrics"]
    cand_metrics = cand_summary["metrics"]

    if ref_metrics["first_clearance_crossing_us"] is not None:
        t_cross = int(ref_metrics["first_clearance_crossing_us"])
        items.append(
            (
                t_cross,
                order,
                {
                    "level": "ERROR",
                    "case_id": case_id,
                    "kind": "ref_first_crossing",
                    "role": "ref",
                    "t_us": t_cross,
                    "message": f"Reference first clearance crossing (< 0 m) at {t_cross / 1e6:.3f} s",
                },
            )
        )
        order += 1

    if cand_metrics["first_clearance_crossing_us"] is not None:
        t_cross = int(cand_metrics["first_clearance_crossing_us"])
        items.append(
            (
                t_cross,
                order,
                {
                    "level": "ERROR",
                    "case_id": case_id,
                    "kind": "cand_first_crossing",
                    "role": "cand",
                    "t_us": t_cross,
                    "message": f"FIFO candidate first clearance crossing (< 0 m) at {t_cross / 1e6:.3f} s",
                },
            )
        )
        order += 1

    t_ref_min = int(ref_metrics["clearance_min_t_us"])
    items.append(
        (
            t_ref_min,
            order,
            {
                "level": "INFO",
                "case_id": case_id,
                "kind": "ref_worst_clearance",
                "role": "ref",
                "t_us": t_ref_min,
                "clearance_m": float(ref_metrics["clearance_m"]),
                "message": (
                    f"Reference worst clearance {ref_metrics['clearance_m'] * 1000.0:+.3f} mm "
                    f"at {t_ref_min / 1e6:.3f} s"
                ),
            },
        )
    )
    order += 1

    t_cand_min = int(cand_metrics["clearance_min_t_us"])
    items.append(
        (
            t_cand_min,
            order,
            {
                "level": "ERROR" if float(cand_metrics["clearance_m"]) < 0.0 else "INFO",
                "case_id": case_id,
                "kind": "cand_worst_clearance",
                "role": "cand",
                "t_us": t_cand_min,
                "clearance_m": float(cand_metrics["clearance_m"]),
                "message": (
                    f"FIFO candidate worst clearance {cand_metrics['clearance_m'] * 1000.0:+.3f} mm "
                    f"at {t_cand_min / 1e6:.3f} s"
                ),
            },
        )
    )

    items.sort(key=lambda item: (item[0], item[1]))
    return [(ts, payload) for ts, _, payload in items]


def _export_worker_main(job_path: Path) -> int:
    """Subprocess entry: write canonical time series and milestone messages with blocking writes."""
    import elodin.db as edb

    job = load_strict_json(job_path)
    db_dir = Path(job["db_dir"])
    ref_data = _load_branch_arrays(Path(job["ref_root"]))
    cand_data = _load_branch_arrays(Path(job["cand_root"]))
    repair_data = (
        _load_branch_arrays(Path(job["repair_root"])) if job.get("repair_root") else None
    )

    dt_us = int(job["physics_dt_us"])
    horizon_us = HORIZON_US
    timestamps = ref_data["timestamps"]
    n_rows = len(timestamps)
    if not np.array_equal(timestamps, cand_data["timestamps"]):
        raise ReplayInvalidError("reference and candidate timestamp vectors do not match")
    if repair_data is not None and not np.array_equal(timestamps, repair_data["timestamps"]):
        raise ReplayInvalidError("reference and repair timestamp vectors do not match")

    comp_channels = _compute_comparison_channels(ref_data, cand_data)

    pose_field = edb.f64[7].labeled("qx", "qy", "qz", "qw", "x", "y", "z")
    schema: dict[str, Any] = {
        "ref.world_pos": pose_field,
        "cand.world_pos": pose_field,
        "ref.clearance_m": edb.f64,
        "cand.clearance_m": edb.f64,
        "ref.y_m": edb.f64,
        "cand.y_m": edb.f64,
        "ref.source_age_ms": edb.f64,
        "cand.source_age_ms": edb.f64,
        "ref.applied_obs_id": edb.i64,
        "cand.applied_obs_id": edb.i64,
        "drift.pos_m": edb.f64,
        "drift.clearance_loss_m": edb.f64,
        "cand.queue_depth": edb.i64,
    }
    if repair_data is not None:
        schema.update(
            {
                "repair.world_pos": pose_field,
                "repair.clearance_m": edb.f64,
                "repair.y_m": edb.f64,
                "repair.source_age_ms": edb.f64,
                "repair.applied_obs_id": edb.i64,
            }
        )

    corridor_schema = {name: pose_field for name in CORRIDOR_STATIC_POSES}
    messages = _build_milestone_messages(
        case_id=str(job["case_id"]),
        onset_us=int(job["onset_us"]),
        duration_us=int(job["duration_us"]),
        ref_summary=ref_data["summary"],
        cand_summary=cand_data["summary"],
        comparison_channels=comp_channels,
    )

    port = allocate_port_block(4)
    addr = f"127.0.0.1:{port}"
    with edb.Server.start(str(db_dir), addr=addr):
        with edb.Client.connect(addr) as client:
            with client.table_writer(schema, maxlen=4096) as writer:
                for i in range(n_rows):
                    t_us = int(timestamps[i])
                    row_values: dict[str, Any] = {
                        "ref.world_pos": ref_data["world_pos"][i],
                        "cand.world_pos": cand_data["world_pos"][i],
                        "ref.clearance_m": float(ref_data["clearance_m"][i]),
                        "cand.clearance_m": float(cand_data["clearance_m"][i]),
                        "ref.y_m": float(ref_data["y_m"][i]),
                        "cand.y_m": float(cand_data["y_m"][i]),
                        "ref.source_age_ms": float(ref_data["source_age_ms"][i]),
                        "cand.source_age_ms": float(cand_data["source_age_ms"][i]),
                        "ref.applied_obs_id": int(ref_data["applied_obs_id"][i]),
                        "cand.applied_obs_id": int(cand_data["applied_obs_id"][i]),
                        "drift.pos_m": float(comp_channels["drift_pos_m"][i]),
                        "drift.clearance_loss_m": float(
                            comp_channels["drift_clearance_loss_m"][i]
                        ),
                        "cand.queue_depth": int(comp_channels["cand_queue_depth"][i]),
                    }
                    if repair_data is not None:
                        row_values["repair.world_pos"] = repair_data["world_pos"][i]
                        row_values["repair.clearance_m"] = float(repair_data["clearance_m"][i])
                        row_values["repair.y_m"] = float(repair_data["y_m"][i])
                        row_values["repair.source_age_ms"] = float(
                            repair_data["source_age_ms"][i]
                        )
                        row_values["repair.applied_obs_id"] = int(
                            repair_data["applied_obs_id"][i]
                        )
                    writer.write(timestamp_us=t_us, values=row_values)
                if writer.dropped != 0:
                    raise ReplayInvalidError(f"table_writer dropped {writer.dropped} rows")
                if writer.last_error is not None:
                    raise ReplayInvalidError(f"table_writer error: {writer.last_error}")

            with client.table_writer(corridor_schema, maxlen=16) as c_writer:
                for t_corridor in (0, horizon_us):
                    c_writer.write(timestamp_us=t_corridor, values=CORRIDOR_STATIC_POSES)
                if c_writer.dropped != 0 or c_writer.last_error is not None:
                    raise ReplayInvalidError(
                        f"corridor writer error: dropped={c_writer.dropped}, err={c_writer.last_error}"
                    )

            for t_msg, payload in messages:
                client.send_msg("margin.event", payload, timestamp_us=t_msg)

            # Drain barrier: confirm server has ingested all rows & messages before stopping
            stop_us = horizon_us + dt_us
            deadline = time.monotonic() + 15.0
            drained = False
            check_comp = "repair.applied_obs_id" if repair_data is not None else "cand.queue_depth"
            while time.monotonic() < deadline:
                try:
                    ts_chk, _ = client.time_series(check_comp, 0, stop_us)
                    ts_drf, _ = client.time_series("drift.pos_m", 0, stop_us)
                    ts_cor, _ = client.time_series("corridor.wall_plus_pos", 0, stop_us)
                    msgs_chk = client.get_msgs("margin.event", 0, horizon_us)
                    if (
                        len(ts_chk) == n_rows
                        and len(ts_drf) == n_rows
                        and len(ts_cor) == 2
                        and len(msgs_chk) == len(messages)
                    ):
                        drained = True
                        break
                except Exception:
                    pass
                time.sleep(0.02)

            if not drained:
                raise ReplayInvalidError(
                    "timed out waiting for Elodin DB server to ingest all exported samples/messages"
                )

    return 0


def _verify_worker_main(job_path: Path) -> int:
    """Fresh subprocess entry: reopen persisted DB, read back all series, verify vs CSV & poses."""
    import elodin.db as edb

    job = load_strict_json(job_path)
    db_dir = Path(job["db_dir"])
    result_path = Path(job["result_path"])

    ref_data = _load_branch_arrays(Path(job["ref_root"]))
    cand_data = _load_branch_arrays(Path(job["cand_root"]))
    repair_data = (
        _load_branch_arrays(Path(job["repair_root"])) if job.get("repair_root") else None
    )

    dt_us = int(job["physics_dt_us"])
    horizon_us = HORIZON_US
    stop_us = horizon_us + dt_us  # exclusive upper bound for time_series!
    expected_ts = np.arange(0, horizon_us + 1, dt_us, dtype=np.int64)
    expected_rows = len(expected_ts)

    comp_channels = _compute_comparison_channels(ref_data, cand_data)
    expected_messages = _build_milestone_messages(
        case_id=str(job["case_id"]),
        onset_us=int(job["onset_us"]),
        duration_us=int(job["duration_us"]),
        ref_summary=ref_data["summary"],
        cand_summary=cand_data["summary"],
        comparison_channels=comp_channels,
    )

    branches: list[tuple[str, dict[str, Any]]] = [("ref", ref_data), ("cand", cand_data)]
    if repair_data is not None:
        branches.append(("repair", repair_data))

    port = allocate_port_block(4)
    addr = f"127.0.0.1:{port}"
    verification_report: dict[str, Any] = {
        "db_dir": str(db_dir),
        "expected_rows": expected_rows,
        "dt_us": dt_us,
        "branches": {},
        "corridor_components": [],
        "messages_verified": 0,
    }

    with edb.Server.start(str(db_dir), addr=addr):
        with edb.Client.connect(addr) as client:
            earliest_ts = int(client.earliest_timestamp())
            if earliest_ts != 0:
                raise ReplayInvalidError(
                    f"persisted DB earliest_timestamp={earliest_ts}, expected 0"
                )
            for prefix, data in branches:
                # 1. Pose 7-vector (qx, qy, qz, qw, x, y, z)
                ts_pos, db_pos = client.time_series(f"{prefix}.world_pos", 0, stop_us)
                if len(ts_pos) != expected_rows or not np.array_equal(ts_pos, expected_ts):
                    raise ReplayInvalidError(
                        f"{prefix}.world_pos timestamps mismatch: len={len(ts_pos)} != {expected_rows}"
                    )
                if db_pos.shape != (expected_rows, 7) or not np.all(np.isfinite(db_pos)):
                    raise ReplayInvalidError(
                        f"{prefix}.world_pos shape/finiteness error: shape={db_pos.shape}"
                    )
                pos_max_err = float(np.max(np.abs(db_pos - data["world_pos"])))
                if pos_max_err > READBACK_FLOAT_TOL:
                    raise ReplayInvalidError(
                        f"{prefix}.world_pos readback error {pos_max_err:.3e} > {READBACK_FLOAT_TOL}"
                    )

                # 2. Clearance, y_m, source_age_ms
                scalar_errs: dict[str, float] = {}
                db_scalars: dict[str, np.ndarray] = {}
                for field_name in ("clearance_m", "y_m", "source_age_ms"):
                    comp = f"{prefix}.{field_name}"
                    ts_s, db_s = client.time_series(comp, 0, stop_us)
                    if len(ts_s) != expected_rows or not np.array_equal(ts_s, expected_ts):
                        raise ReplayInvalidError(f"{comp} timestamp mismatch")
                    if db_s.shape != (expected_rows,) or not np.all(np.isfinite(db_s)):
                        raise ReplayInvalidError(f"{comp} shape/finiteness error: {db_s.shape}")
                    err = float(np.max(np.abs(db_s - data[field_name])))
                    if err > READBACK_FLOAT_TOL:
                        raise ReplayInvalidError(
                            f"{comp} readback error {err:.3e} > {READBACK_FLOAT_TOL}"
                        )
                    scalar_errs[field_name] = err
                    db_scalars[field_name] = db_s

                # 3. Applied obs ID (exact int64)
                ts_obs, db_obs = client.time_series(f"{prefix}.applied_obs_id", 0, stop_us)
                if len(ts_obs) != expected_rows or not np.array_equal(ts_obs, expected_ts):
                    raise ReplayInvalidError(f"{prefix}.applied_obs_id timestamp mismatch")
                if db_obs.shape != (expected_rows,) or not np.array_equal(
                    db_obs, data["applied_obs_id"]
                ):
                    raise ReplayInvalidError(f"{prefix}.applied_obs_id values mismatch")

                # 4. INDEPENDENT clearance recomputation directly from persisted DB pose y = world_pos[:, 5]
                recomputed_clearance = (
                    BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M - np.abs(db_pos[:, 5])
                )
                indep_clearance_err = float(
                    np.max(np.abs(recomputed_clearance - db_scalars["clearance_m"]))
                )
                if indep_clearance_err > READBACK_FLOAT_TOL:
                    raise ReplayInvalidError(
                        f"{prefix} independent DB pose clearance mismatch: {indep_clearance_err:.3e}"
                    )
                recomputed_min_clearance = float(np.min(recomputed_clearance))
                summary_min_clearance = float(data["summary"]["metrics"]["clearance_m"])
                if abs(recomputed_min_clearance - summary_min_clearance) > READBACK_FLOAT_TOL:
                    raise ReplayInvalidError(
                        f"{prefix} persisted DB min clearance {recomputed_min_clearance} "
                        f"disagrees with summary.json {summary_min_clearance}"
                    )

                verification_report["branches"][prefix] = {
                    "rows": expected_rows,
                    "world_pos_max_err": pos_max_err,
                    "clearance_max_err": scalar_errs["clearance_m"],
                    "y_max_err": scalar_errs["y_m"],
                    "source_age_ms_max_err": scalar_errs["source_age_ms"],
                    "independent_pose_clearance_max_err": indep_clearance_err,
                    "recomputed_min_clearance_m": recomputed_min_clearance,
                }

            # 4b. Verify stored-reference drift & FIFO backlog channels
            for comp_name, exp_arr in (
                ("drift.pos_m", comp_channels["drift_pos_m"]),
                ("drift.clearance_loss_m", comp_channels["drift_clearance_loss_m"]),
            ):
                ts_d, vals_d = client.time_series(comp_name, 0, stop_us)
                if len(ts_d) != expected_rows or not np.array_equal(ts_d, expected_ts):
                    raise ReplayInvalidError(f"{comp_name} timestamp mismatch")
                if vals_d.shape != (expected_rows,) or not np.all(np.isfinite(vals_d)):
                    raise ReplayInvalidError(f"{comp_name} shape/finiteness error")
                d_err = float(np.max(np.abs(vals_d - exp_arr)))
                if d_err > READBACK_FLOAT_TOL:
                    raise ReplayInvalidError(
                        f"{comp_name} readback error {d_err:.3e} > {READBACK_FLOAT_TOL}"
                    )
            ts_q, vals_q = client.time_series("cand.queue_depth", 0, stop_us)
            if len(ts_q) != expected_rows or not np.array_equal(ts_q, expected_ts):
                raise ReplayInvalidError("cand.queue_depth timestamp mismatch")
            if not np.array_equal(vals_q, comp_channels["cand_queue_depth"]):
                raise ReplayInvalidError("cand.queue_depth values mismatch")
            verification_report["drift_channels_verified"] = True
            verification_report["max_pos_drift_m"] = float(comp_channels["max_pos_drift_m"])

            # 5. Corridor boundary static poses
            expected_corridor_ts = np.array([0, horizon_us], dtype=np.int64)
            for comp_name, expected_vec in CORRIDOR_STATIC_POSES.items():
                ts_c, vals_c = client.time_series(comp_name, 0, stop_us)
                if not np.array_equal(ts_c, expected_corridor_ts):
                    raise ReplayInvalidError(f"{comp_name} corridor timestamps mismatch: {ts_c}")
                if vals_c.shape != (2, 7) or not np.all(np.isfinite(vals_c)):
                    raise ReplayInvalidError(f"{comp_name} corridor shape/finiteness error")
                expected_arr = np.vstack([expected_vec, expected_vec])
                if float(np.max(np.abs(vals_c - expected_arr))) > READBACK_FLOAT_TOL:
                    raise ReplayInvalidError(f"{comp_name} corridor values mismatch")
                verification_report["corridor_components"].append(comp_name)

            # 6. Event messages
            db_msgs = client.get_msgs("margin.event", 0, horizon_us)
            if len(db_msgs) != len(expected_messages):
                raise ReplayInvalidError(
                    f"margin.event count mismatch: DB has {len(db_msgs)}, expected {len(expected_messages)}"
                )
            for (db_ts, db_payload), (exp_ts, exp_payload) in zip(db_msgs, expected_messages):
                if int(db_ts) != int(exp_ts):
                    raise ReplayInvalidError(
                        f"margin.event timestamp mismatch: DB {db_ts} != expected {exp_ts}"
                    )
                if not isinstance(db_payload, dict) or db_payload.get("kind") != exp_payload["kind"]:
                    raise ReplayInvalidError(
                        f"margin.event payload mismatch at {db_ts}: DB={db_payload!r}, expected={exp_payload!r}"
                    )
            verification_report["messages_verified"] = len(db_msgs)

    result_path.write_text(json.dumps(verification_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


def _run_subprocess_worker(flag: str, job_payload: dict[str, Any], timeout_s: int = 120) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".json",
        prefix="margin_replay_job_",
        delete=False,
    ) as tf:
        job_path = Path(tf.name)
        json.dump(job_payload, tf, allow_nan=False)

    env = dict(os.environ)
    tools_bin = str((REPO_ROOT / ".tools" / "bin").resolve())
    venv_bin = str(Path(sys.executable).resolve().parent)
    env["PATH"] = f"{venv_bin}{os.pathsep}{tools_bin}{os.pathsep}{env.get('PATH', '')}"

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "margin.replay", flag, str(job_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise ReplayInvalidError(
                f"replay worker {flag} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout.strip()}\nSTDERR:\n{proc.stderr.strip()}"
            )
    finally:
        try:
            job_path.unlink(missing_ok=True)
        except OSError:
            pass


def export_comparison_db(
    source_dir: Path,
    duration_ms: int,
    *,
    output_db: Path | None = None,
) -> dict[str, Any]:
    """Export, verify in fresh subprocess, compact, and re-verify a standalone comparison DB."""
    ensure_cranelift_backend()
    sources = resolve_replay_sources(source_dir, duration_ms)
    elodin_db_bin = resolve_tool_binary("elodin-db", REPO_ROOT)

    case_id = sources["case_id"]
    if output_db is not None:
        dest_db = _validate_safe_path(Path(output_db), "output_db")
    else:
        dest_db = (sources["source_root"] / "replay" / case_id).resolve()

    dest_db.parent.mkdir(parents=True, exist_ok=True)
    staging_db = dest_db.parent / f".{dest_db.name}.staging.{os.getpid()}"
    if staging_db.exists():
        shutil.rmtree(staging_db)

    base_job: dict[str, Any] = {
        "db_dir": str(staging_db),
        "case_id": case_id,
        "onset_us": ONSET_US,
        "duration_us": sources["duration_us"],
        "physics_dt_us": sources["physics_dt_us"],
        "ref_root": str(sources["ref_root"]),
        "cand_root": str(sources["cand_root"]),
        "repair_root": str(sources["repair_root"]) if sources["repair_root"] is not None else None,
    }

    try:
        # 1. Separate export subprocess (blocking writes + ingest drain + clean server stop)
        _run_subprocess_worker("--_export-worker", base_job)

        # 2. First fresh readback verification subprocess (pre-compaction)
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix="margin_verify_pre_", delete=False
        ) as vf1:
            pre_verify_path = Path(vf1.name)
        try:
            _run_subprocess_worker(
                "--_verify-worker",
                {**base_job, "result_path": str(pre_verify_path)},
            )
            pre_verify = load_strict_json(pre_verify_path)
        finally:
            pre_verify_path.unlink(missing_ok=True)

        size_before_compact = _dir_size_stats(staging_db)

        # 3. Compact AFTER all writers and readers have completely exited
        compact_proc = subprocess.run(
            [str(elodin_db_bin), "compact", str(staging_db)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if compact_proc.returncode != 0:
            raise ReplayInvalidError(
                f"elodin-db compact failed (rc={compact_proc.returncode}): "
                f"{compact_proc.stderr.strip() or compact_proc.stdout.strip()}"
            )

        size_after_compact = _dir_size_stats(staging_db)

        # 4. Second fresh readback verification subprocess (post-compaction!)
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix="margin_verify_post_", delete=False
        ) as vf2:
            post_verify_path = Path(vf2.name)
        try:
            _run_subprocess_worker(
                "--_verify-worker",
                {**base_job, "result_path": str(post_verify_path)},
            )
            post_verify = load_strict_json(post_verify_path)
        finally:
            post_verify_path.unlink(missing_ok=True)

        # 5. Same-filesystem atomic move into final destination (never shutil.copytree!)
        if dest_db.exists():
            shutil.rmtree(dest_db)
        staging_db.rename(dest_db)
    except Exception:
        if staging_db.exists():
            shutil.rmtree(staging_db, ignore_errors=True)
        raise

    post_verify["db_dir"] = str(dest_db)
    receipt: dict[str, Any] = {
        "schema": REPLAY_RECEIPT_SCHEMA_ID,
        "case_id": case_id,
        "duration_ms": duration_ms,
        "duration_us": sources["duration_us"],
        "physics_dt_us": sources["physics_dt_us"],
        "pair_classification": sources["pair_classification"],
        "db_path": str(dest_db),
        "schematic_path": str((REPO_ROOT / "schematic.py").resolve()),
        "has_repair": sources["repair_root"] is not None,
        "verified_pre_compact": True,
        "verified_post_compact": True,
        "size_before_compact": size_before_compact,
        "size_after_compact": size_after_compact,
        "compact_output": (compact_proc.stdout or compact_proc.stderr).strip(),
        "pre_compact_verification": pre_verify,
        "post_compact_verification": post_verify,
    }

    receipt_path = dest_db.parent / f"{case_id}_replay_receipt.json"
    tmp_receipt = dest_db.parent / f".{receipt_path.name}.tmp.{os.getpid()}"
    tmp_receipt.write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_receipt, receipt_path)
    receipt["receipt_path"] = str(receipt_path)
    return receipt


def build_editor_argv(db_path: Path, schematic_path: Path | None = None) -> list[str]:
    """Build argv array for read-only Elodin v0.22.0 Editor replay (never a shell string)."""
    elodin_bin = resolve_tool_binary("elodin", REPO_ROOT)
    schem = (schematic_path or (REPO_ROOT / "schematic.py")).resolve()
    return [
        str(elodin_bin),
        "editor",
        "--read-only",
        "--schematic",
        str(schem),
        str(Path(db_path).resolve()),
    ]


def build_live_editor_argv(addr: str, schematic_path: Path | None = None) -> list[str]:
    """Build argv array for connecting Elodin v0.22.0 Editor to a live db-client server."""
    elodin_bin = resolve_tool_binary("elodin", REPO_ROOT)
    schem = (schematic_path or (REPO_ROOT / "schematic.py")).resolve()
    return [
        str(elodin_bin),
        "editor",
        "--schematic",
        str(schem),
        addr,
    ]


def stream_live_comparison(
    source_dir: Path,
    duration_ms: int,
    *,
    speed: float = 1.0,
    start_s: float = 0.0,
    live_addr: str | None = None,
    launch_editor: bool = True,
    editor_warmup_s: float = 1.5,
    on_ready: Any | None = None,
) -> dict[str, Any]:
    """Stream canonical flight comparison ticks live into Elodin DB & Editor (`db-client` pattern).

    Emits all vehicle poses, clearance, source age, stored-reference drift (`drift.pos_m`,
    `drift.clearance_loss_m`), live FIFO queue backlog (`cand.queue_depth`), and real-time
    milestone/drift alerts on `margin.event` paced by `speed`.
    """
    import elodin.db as edb

    ensure_cranelift_backend()
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0.0:
        raise ReplayIncompatibleError(f"--speed must be a positive finite number, got {speed!r}")
    if isinstance(start_s, bool) or not isinstance(start_s, (int, float)) or not math.isfinite(start_s) or start_s < 0.0 or start_s >= HORIZON_US / 1e6:
        raise ReplayIncompatibleError(f"--start-s must be in [0, {HORIZON_US / 1e6}), got {start_s!r}")

    sources = resolve_replay_sources(source_dir, duration_ms)
    ref_data = _load_branch_arrays(sources["ref_root"])
    cand_data = _load_branch_arrays(sources["cand_root"])
    repair_data = (
        _load_branch_arrays(sources["repair_root"]) if sources["repair_root"] is not None else None
    )
    drift_summary = analyze_pair_drift(sources["ref_root"], sources["cand_root"])
    comp_channels = _compute_comparison_channels(ref_data, cand_data)

    timestamps = ref_data["timestamps"]
    n_rows = len(timestamps)
    if not np.array_equal(timestamps, cand_data["timestamps"]):
        raise ReplayInvalidError("reference and candidate timestamp vectors do not match")

    messages = _build_milestone_messages(
        case_id=sources["case_id"],
        onset_us=ONSET_US,
        duration_us=sources["duration_us"],
        ref_summary=ref_data["summary"],
        cand_summary=cand_data["summary"],
        comparison_channels=comp_channels,
    )

    pose_field = edb.f64[7].labeled("qx", "qy", "qz", "qw", "x", "y", "z")
    schema: dict[str, Any] = {
        "ref.world_pos": pose_field,
        "cand.world_pos": pose_field,
        "ref.clearance_m": edb.f64,
        "cand.clearance_m": edb.f64,
        "ref.y_m": edb.f64,
        "cand.y_m": edb.f64,
        "ref.source_age_ms": edb.f64,
        "cand.source_age_ms": edb.f64,
        "ref.applied_obs_id": edb.i64,
        "cand.applied_obs_id": edb.i64,
        "drift.pos_m": edb.f64,
        "drift.clearance_loss_m": edb.f64,
        "cand.queue_depth": edb.i64,
    }
    if repair_data is not None:
        schema.update(
            {
                "repair.world_pos": pose_field,
                "repair.clearance_m": edb.f64,
                "repair.y_m": edb.f64,
                "repair.source_age_ms": edb.f64,
                "repair.applied_obs_id": edb.i64,
            }
        )
    corridor_schema = {name: pose_field for name in CORRIDOR_STATIC_POSES}

    start_us = int(round(start_s * 1e6))
    start_idx = int(np.searchsorted(timestamps, start_us, side="left"))
    if start_idx >= n_rows:
        start_idx = 0

    own_server = live_addr is None
    if own_server:
        port = allocate_port_block(4)
        addr = f"127.0.0.1:{port}"
    else:
        addr = str(live_addr).strip()

    tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="margin_live_db_") if own_server else None
    editor_proc: subprocess.Popen[Any] | None = None
    rows_streamed = 0
    msgs_sent = 0
    t_wall_start = time.monotonic()

    try:
        server_ctx = (
            edb.Server.start(str(Path(tmp_dir_ctx.name) / "live_db"), addr=addr)  # type: ignore[union-attr]
            if own_server
            else None
        )
        if server_ctx is not None:
            server_ctx.__enter__()
        try:
            if launch_editor:
                env = dict(os.environ)
                tools_bin = str((REPO_ROOT / ".tools" / "bin").resolve())
                venv_bin = str(Path(sys.executable).resolve().parent)
                env["PATH"] = f"{venv_bin}{os.pathsep}{tools_bin}{os.pathsep}{env.get('PATH', '')}"
                editor_argv = build_live_editor_argv(addr)
                print(
                    f"[live] launching Elodin Editor connected to {addr}: {' '.join(editor_argv)}",
                    flush=True,
                )
                editor_proc = subprocess.Popen(editor_argv, env=env)
                if editor_warmup_s > 0:
                    time.sleep(editor_warmup_s)

            with edb.Client.connect(addr) as client:
                with client.table_writer(corridor_schema, maxlen=16) as c_writer:
                    c_writer.write(timestamp_us=int(timestamps[start_idx]), values=CORRIDOR_STATIC_POSES)
                    c_writer.write(timestamp_us=HORIZON_US, values=CORRIDOR_STATIC_POSES)

                if on_ready is not None:
                    on_ready(addr)

                msg_idx = 0
                while msg_idx < len(messages) and messages[msg_idx][0] < int(timestamps[start_idx]):
                    msg_idx += 1

                # Batch writes smoothly (~60 Hz wall cadence while preserving exact 500 Hz canonical ticks)
                dt_s = sources["physics_dt_us"] / 1e6
                chunk_size = max(1, int(round((1.0 / 60.0) * speed / dt_s)))
                chunk_size = min(chunk_size, 250)

                stream_t0 = time.monotonic()
                sim_t0_s = int(timestamps[start_idx]) / 1e6

                with client.table_writer(schema, maxlen=4096) as writer:
                    for i in range(start_idx, n_rows):
                        t_us = int(timestamps[i])
                        row_values: dict[str, Any] = {
                            "ref.world_pos": ref_data["world_pos"][i],
                            "cand.world_pos": cand_data["world_pos"][i],
                            "ref.clearance_m": float(ref_data["clearance_m"][i]),
                            "cand.clearance_m": float(cand_data["clearance_m"][i]),
                            "ref.y_m": float(ref_data["y_m"][i]),
                            "cand.y_m": float(cand_data["y_m"][i]),
                            "ref.source_age_ms": float(ref_data["source_age_ms"][i]),
                            "cand.source_age_ms": float(cand_data["source_age_ms"][i]),
                            "ref.applied_obs_id": int(ref_data["applied_obs_id"][i]),
                            "cand.applied_obs_id": int(cand_data["applied_obs_id"][i]),
                            "drift.pos_m": float(comp_channels["drift_pos_m"][i]),
                            "drift.clearance_loss_m": float(
                                comp_channels["drift_clearance_loss_m"][i]
                            ),
                            "cand.queue_depth": int(comp_channels["cand_queue_depth"][i]),
                        }
                        if repair_data is not None:
                            row_values["repair.world_pos"] = repair_data["world_pos"][i]
                            row_values["repair.clearance_m"] = float(repair_data["clearance_m"][i])
                            row_values["repair.y_m"] = float(repair_data["y_m"][i])
                            row_values["repair.source_age_ms"] = float(
                                repair_data["source_age_ms"][i]
                            )
                            row_values["repair.applied_obs_id"] = int(
                                repair_data["applied_obs_id"][i]
                            )
                        writer.write(timestamp_us=t_us, values=row_values)
                        rows_streamed += 1

                        while msg_idx < len(messages) and messages[msg_idx][0] <= t_us:
                            m_ts, m_payload = messages[msg_idx]
                            client.send_msg("margin.event", m_payload, timestamp_us=m_ts)
                            msgs_sent += 1
                            print(
                                f"[live t={m_ts / 1e6:6.3f}s] {m_payload['kind']}: {m_payload['message']}",
                                flush=True,
                            )
                            msg_idx += 1

                        if (i - start_idx + 1) % chunk_size == 0:
                            if editor_proc is not None and editor_proc.poll() is not None:
                                break
                            target_wall = ((t_us / 1e6) - sim_t0_s) / speed
                            remain = target_wall - (time.monotonic() - stream_t0)
                            if remain > 0.001:
                                time.sleep(remain)

                    if writer.dropped != 0:
                        raise ReplayInvalidError(f"live table_writer dropped {writer.dropped} rows")
                    if writer.last_error is not None:
                        raise ReplayInvalidError(f"live table_writer error: {writer.last_error}")

                # Confirm ingestion barrier on live server before closing client
                stop_us = HORIZON_US + sources["physics_dt_us"]
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    try:
                        ts_chk, _ = client.time_series("drift.pos_m", int(timestamps[start_idx]), stop_us)
                        if len(ts_chk) >= rows_streamed:
                            break
                    except Exception:
                        pass
                    time.sleep(0.02)

            if editor_proc is not None:
                print(
                    "[live] stream complete; Elodin Editor remains open for inspection (close window or Ctrl-C to exit)",
                    flush=True,
                )
                try:
                    editor_proc.wait()
                except KeyboardInterrupt:
                    editor_proc.terminate()
        finally:
            if editor_proc is not None and editor_proc.poll() is None:
                editor_proc.terminate()
                try:
                    editor_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    editor_proc.kill()
            if server_ctx is not None:
                server_ctx.__exit__(None, None, None)
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()

    return {
        "case_id": sources["case_id"],
        "duration_ms": duration_ms,
        "pair_classification": sources["pair_classification"],
        "live_addr": addr,
        "speed": float(speed),
        "start_s": float(start_s),
        "rows_streamed": rows_streamed,
        "messages_sent": msgs_sent,
        "elapsed_s": time.monotonic() - t_wall_start,
        "drift": drift_summary,
    }


def cli_replay(args: Namespace) -> int:
    """Implementation of `margin replay <source_dir> --duration-ms <ms> [--no-editor] [--live ...]`."""
    live_mode = bool(getattr(args, "live", False))
    if live_mode:
        try:
            res = stream_live_comparison(
                Path(args.source_dir),
                args.duration_ms,
                speed=float(getattr(args, "speed", 1.0)),
                start_s=float(getattr(args, "start_s", 0.0)),
                live_addr=getattr(args, "live_addr", None),
                launch_editor=not bool(getattr(args, "no_editor", False)),
            )
        except (ReplayIncompatibleError, IncompatibleRuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_INCOMPATIBLE
        except ReplayInvalidError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_INVALID
        print(
            f"[live] done case={res['case_id']} rows={res['rows_streamed']} msgs={res['messages_sent']} "
            f"drift_status={res['drift']['drift_status']} "
            f"max_drift={res['drift']['max_pos_drift_m'] * 1000.0:.1f} mm "
            f"AoI_excess={res['drift']['post_recovery_staleness_excess_ms_s']:.2f} ms*s "
            f"elapsed={res['elapsed_s']:.2f} s"
        )
        return EXIT_OK

    try:
        ensure_cranelift_backend()
        receipt = export_comparison_db(Path(args.source_dir), args.duration_ms)
    except (ReplayIncompatibleError, IncompatibleRuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCOMPATIBLE
    except ReplayInvalidError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID

    db_path = Path(receipt["db_path"])
    post = receipt["post_compact_verification"]
    before_mb = receipt["size_before_compact"]["apparent_bytes"] / (1024 * 1024)
    after_mb = receipt["size_after_compact"]["apparent_bytes"] / (1024 * 1024)
    alloc_mb = receipt["size_after_compact"]["allocated_bytes"] / (1024 * 1024)

    print(
        f"[replay] case={receipt['case_id']} classification={receipt['pair_classification']} "
        f"rows={post['expected_rows']} dt_us={post['dt_us']} msgs={post['messages_verified']}"
    )
    for role_name, stats in post["branches"].items():
        print(
            f"  [{role_name:6s}] min_clearance={stats['recomputed_min_clearance_m'] * 1000.0:+.3f} mm "
            f"pose_err={stats['world_pos_max_err']:.2e} "
            f"indep_clr_err={stats['independent_pose_clearance_max_err']:.2e}"
        )
    print(
        f"[compact] apparent {before_mb:.1f} MiB -> {after_mb:.2f} MiB "
        f"(allocated {alloc_mb:.2f} MiB) | db={db_path}"
    )

    editor_argv = build_editor_argv(db_path)
    if args.no_editor:
        print(f"[editor] skipped (--no-editor); launch command: {' '.join(editor_argv)}")
        return EXIT_OK

    env = dict(os.environ)
    tools_bin = str((REPO_ROOT / ".tools" / "bin").resolve())
    venv_bin = str(Path(sys.executable).resolve().parent)
    env["PATH"] = f"{venv_bin}{os.pathsep}{tools_bin}{os.pathsep}{env.get('PATH', '')}"

    print(f"[editor] launching read-only Elodin Editor: {' '.join(editor_argv)}")
    proc = subprocess.run(editor_argv, env=env)
    return EXIT_OK if proc.returncode == 0 else EXIT_INVALID


def _worker_cli() -> int:
    parser = argparse.ArgumentParser(prog="python -m margin.replay")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--_export-worker", type=Path, dest="export_job")
    group.add_argument("--_verify-worker", type=Path, dest="verify_job")
    args = parser.parse_args()
    if args.export_job is not None:
        return _export_worker_main(args.export_job)
    return _verify_worker_main(args.verify_job)


if __name__ == "__main__":
    raise SystemExit(_worker_cli())
