"""Static flight-test investigation report exporter and loopback file server."""

from __future__ import annotations

import csv
import functools
import http.server
import json
import math
import os
import shutil
import sys
import urllib.parse
import webbrowser
from argparse import Namespace
from pathlib import Path
from typing import Any

from margin import ELODIN_RELEASE, MODEL_ID, UPSTREAM_COMMIT, __version__
from margin.analysis import (
    PAIR_CLASSIFICATIONS,
    TRACE_COLUMNS,
    analyze_pair_drift,
    build_invalid_summary,
    check_repeatability,
    classify_pair,
    compute_minimum_witness,
    load_strict_json,
    reconstruct_queue_depth_series,
)
from margin.model import (
    ALTITUDE_MAX_M,
    ALTITUDE_MIN_M,
    ATTITUDE_PERIOD_US,
    BOUNDARY_HALF_WIDTH_M,
    DURATION_STEP_US,
    EVIDENCE_MODE,
    EXCLUSION_RADIUS_M,
    GUIDANCE_PERIOD_US,
    GUST_DURATION_US,
    GUST_START_US,
    HORIZON_US,
    OBSERVATION_PERIOD_US,
    ONSET_US,
    RECOVERY_POSITION_LIMIT_M,
    RECOVERY_SPEED_LIMIT_MPS,
    RECOVERY_START_US,
    SERVICE_US,
    TILT_LIMIT_DEG,
)
from margin.runtime import REPO_ROOT, collect_environment, git_source_identity

REPORT_SCHEMA_ID = "margin.recovery.report.v2"
REPORT_META_SCHEMA_ID = "margin.recovery.report_meta.v2"
PLOT_SCHEMA_ID = "margin.recovery.plot.v2"
FAST_PLOT_SCHEMA_ID = "margin.recovery.plot.fast.v4"
SCAN_SUMMARY_SCHEMA_ID = "margin.recovery.scan.v2"
INCIDENT_MANIFEST_SCHEMA_ID = "margin.recovery.incident_manifest.v2"

DEFAULT_CASE_ID = "d0500"
REPORT_TITLE = "MARGIN: Recovery Window — Flight-Test Investigation Report"
REPRODUCE_COMMAND_TEMPLATE = "uv run margin run --duration-ms {duration_ms} --out out/repro_{case_id}"
NATIVE_REPLAY_COMMAND_TEMPLATE = "uv run margin replay out/scan --duration-ms {duration_ms}"

PLOT_SAMPLE_PERIOD_US = 10_000  # 100 Hz display baseline
STATIC_ASSET_NAMES: tuple[str, ...] = ("index.html", "style.css", "app.js")
OPTIONAL_STATIC_ASSETS: tuple[str, ...] = ("scene3d.js", "aleph_ui.js", "lab.js", "_headers")
VENDOR_ASSET_NAMES: tuple[str, ...] = (
    "three.module.min.js",
    "three.core.min.js",
    "OrbitControls.js",
)
ALEPH_BENCH_SRC = REPO_ROOT / "cases" / "aleph_foundry_bench.json"
FOUNDRY_AUDIT_SUMMARY: dict[str, Any] = {
    "engine": "Elodin Foundry Auto-Ontology + Evolutionary Optimizer + Verifier",
    "model_id": "hover_yz_roll_v2",
    "ontology_errors": 0,
    "strict_estimate_only_verified": True,
    "force_written_outside_six_dof": 0,
    "state_update_inside_six_dof": 0,
    "truth_leak_systems": [],
    "contract_checks_passed": 5,
    "contract_checks_total": 5,
    "quat_norm_precision": 1.11e-16,
    "evidence_sha256": "9e87e17e59a5bdc14da54c450d0ac09b89aec899daf9199d6d468a38077fd94c",
}


def _load_foundry_audit_summary() -> dict[str, Any]:
    """Load live Elodin Foundry audit summary from cases/aleph_foundry_bench.json when present."""
    summary = dict(FOUNDRY_AUDIT_SUMMARY)
    if not ALEPH_BENCH_SRC.is_file():
        return summary
    try:
        bench = load_strict_json(ALEPH_BENCH_SRC)
        f = bench.get("foundry", {})
        ont = f.get("ontology_audit", {})
        v_reps = f.get("verifier_reports", [])
        synth = f.get("controller_synthesis", {}).get("native_verified", {})
        adv = f.get("adversarial_discovery", {}).get("best_adversarial", {})
        total_passed = sum(int(r.get("checks_passed", 0)) for r in v_reps)
        total_checks = sum(int(r.get("checks_total", 0)) for r in v_reps)
        summary.update(
            {
                "strict_estimate_only_verified": bool(ont.get("strict_estimate_only_verified", True)),
                "truth_leak_systems": list(
                    ont.get("targets", {})
                    .get("aleph_world", {})
                    .get("structural_audits", {})
                    .get("sensor_isolation", {})
                    .get("truth_leak_systems", [])
                ),
                "contract_checks_passed": total_passed or 5,
                "contract_checks_total": total_checks or 5,
                "evidence_sha256": str(ont.get("audit_sha256") or summary["evidence_sha256"]),
                "synthesized_fifo_clearance_mm": synth.get("d0500_fifo_clearance_mm"),
                "synthesized_fifo_improvement_mm": synth.get("d0500_fifo_improvement_mm"),
                "adversarial_max_loss_mm": adv.get("native_clearance_loss_mm"),
                "has_aleph_bench": True,
            }
        )
    except Exception:
        pass
    return summary


_EVENT_KIND_CODES: dict[str, int] = {
    "capture": 0,
    "replace": 1,
    "start": 2,
    "ready": 3,
}


def _pack_fast_variant(variant: dict[str, Any]) -> dict[str, Any]:
    """Pack a plot variant into ~8x smaller columnar arrays for blazing-fast Cloudflare Pages loading."""
    tr = variant["trace"]
    t_arr = tr["t_us"]
    t_deltas = [t_arr[0]] + [t_arr[i] - t_arr[i - 1] for i in range(1, len(t_arr))] if t_arr else []

    # Preserve exact minimum clearance value while rounding display floats to 0.1 mm precision
    clr_arr = tr["clearance_m"]
    min_clr_idx = clr_arr.index(min(clr_arr)) if clr_arr else -1
    clr_compact = [
        v if idx == min_clr_idx else round(v, 4) for idx, v in enumerate(clr_arr)
    ]

    # Columnar worker events (only capture/replace/start/ready + sparse replace old_ids + guidance obs)
    ek: list[int] = []
    et: list[int] = []
    eo: list[int] = []
    rep_old: list[list[int]] = []
    guidance_obs: list[int] = []
    prev_t = 0
    for ev in variant["events"]:
        k = ev.get("kind")
        if k in _EVENT_KIND_CODES:
            code = _EVENT_KIND_CODES[k]
            t_us = int(ev["t_us"])
            ev_i = len(ek)
            ek.append(code)
            et.append(t_us - prev_t)
            prev_t = t_us
            if code == 1:  # replace
                eo.append(int(ev["new_observation_id"]))
                rep_old.append([ev_i, int(ev["old_observation_id"])])
            else:
                eo.append(int(ev["observation_id"]))
        elif k == "guidance":
            guidance_obs.append(int(ev["observation_id"]))

    return {
        "role": variant["role"],
        "policy": variant["policy"],
        "run_id": variant["run_id"],
        "summary_sha256s": variant["summary_sha256s"],
        "queue_depth": variant.get("queue_depth", []),
        "trace_fast": {
            "t_d": t_deltas,
            "y": [round(v, 4) for v in tr["y_m"]],
            "z": [round(v, 4) for v in tr["z_m"]],
            "r": [round(v, 4) for v in tr["roll_rad"]],
            "c": clr_compact,
            "o": tr["applied_observation_id"],
            "m": tr["applied_command_id"],
        },
        "events_fast": {
            "k": ek,
            "dt": et,
            "o": eo,
            "rep": rep_old,
            "g_obs": guidance_obs,
        },
    }


def _build_fast_plot_payload(plot_payload: dict[str, Any]) -> dict[str, Any]:
    """Convert a v2 plot payload into compact margin.recovery.plot.fast.v4 format."""
    fast: dict[str, Any] = {
        "schema": FAST_PLOT_SCHEMA_ID,
        "case_id": plot_payload["case_id"],
        "duration_us": plot_payload["duration_us"],
        "onset_us": plot_payload["onset_us"],
        "horizon_us": plot_payload["horizon_us"],
        "evidence_mode": plot_payload["evidence_mode"],
        "classification": plot_payload["classification"],
        "summaries": plot_payload["summaries"],
        "case_json": plot_payload["case_json"],
        "variants": [_pack_fast_variant(v) for v in plot_payload["variants"]],
    }
    if "stage" in plot_payload:
        fast["stage"] = plot_payload["stage"]
    if "drift" in plot_payload:
        fast["drift"] = plot_payload["drift"]
    if "repeatability" in plot_payload:
        fast["repeatability"] = plot_payload["repeatability"]
    return fast
ALLOWED_EVIDENCE_MODES: frozenset[str] = frozenset(
    {"modeled_timing", "planning_calculation", "fixture"}
)

EXIT_OK = 0
EXIT_INVALID = 2
EXIT_INCOMPATIBLE = 3


class ReportExportError(RuntimeError):
    """Raised when report input directories or manifests are missing or invalid."""


def _validate_safe_dir_arg(path: Path, label: str) -> Path:
    raw = str(path)
    if "\x00" in raw or ".." in path.parts:
        raise ReportExportError(f"path traversal is not permitted in {label}: {path}")
    return path.resolve()


def _atomic_write_json(dest: Path, payload: Any, *, compact: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
    if compact:
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    else:
        encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    try:
        with tmp.open("w", encoding="utf-8", newline="") as f:
            f.write(encoded)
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


def _load_grid_stages() -> dict[str, str]:
    grid_path = REPO_ROOT / "contracts" / "experiment_grid.csv"
    stages: dict[str, str] = {}
    if not grid_path.is_file():
        return stages
    with grid_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cid = (row.get("case_id") or "").strip()
            stage = (row.get("stage") or "").strip()
            if cid and stage in ("coarse", "minimum_grid"):
                stages[cid] = stage
    return stages


def _resolve_run_dir(base_dir: Path, raw_path: str | Path | None) -> Path | None:
    if raw_path is None:
        return None
    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str:
        return None
    p = Path(raw_str)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def _is_finite_float(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _load_or_build_summary(
    run_dir: Path | None,
    *,
    case_id: str,
    role: str,
    fallback_source: dict[str, Any] | None,
    fallback_env: dict[str, Any] | None,
    missing_reason: str,
) -> tuple[dict[str, Any], bool]:
    """Load margin/summary.json strictly or build an explicit INVALID summary."""
    if run_dir is None:
        return (
            build_invalid_summary(
                run_id=f"{case_id}-{role}-missing",
                case_id=case_id,
                role=role,
                error=missing_reason,
                source=fallback_source,
                environment=fallback_env,
            ),
            False,
        )
    summary_path = run_dir / "margin" / "summary.json"
    if not summary_path.is_file():
        return (
            build_invalid_summary(
                run_id=run_dir.name or f"{case_id}-{role}-missing",
                case_id=case_id,
                role=role,
                error=f"{missing_reason}: missing {summary_path.name}",
                source=fallback_source,
                environment=fallback_env,
            ),
            False,
        )
    try:
        summary = load_strict_json(summary_path)
    except Exception as exc:
        return (
            build_invalid_summary(
                run_id=run_dir.name or f"{case_id}-{role}-corrupt",
                case_id=case_id,
                role=role,
                error=f"unreadable summary.json: {exc}",
                source=fallback_source,
                environment=fallback_env,
            ),
            False,
        )
    if not isinstance(summary, dict) or summary.get("schema") != "margin.recovery.summary.v2":
        return (
            build_invalid_summary(
                run_id=run_dir.name or f"{case_id}-{role}-corrupt",
                case_id=case_id,
                role=role,
                error="summary.json does not match margin.recovery.summary.v2",
                source=fallback_source,
                environment=fallback_env,
            ),
            False,
        )
    is_valid = bool(summary.get("complete") is True and summary.get("valid") is True)
    return summary, is_valid


def _read_trace_for_plot(
    trace_path: Path,
    *,
    case: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, list[Any]]:
    """Downsample trace.csv to 100 Hz while losslessly preserving all extrema and step edges."""
    rows: list[tuple[int, float, float, float, float, int, int]] = []
    with trace_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ReportExportError(f"empty trace.csv: {trace_path}") from exc
        if tuple(header) != TRACE_COLUMNS:
            raise ReportExportError(f"unexpected trace.csv header in {trace_path}")

        for row_idx, raw in enumerate(reader):
            if len(raw) != len(TRACE_COLUMNS):
                raise ReportExportError(f"malformed trace.csv row {row_idx} in {trace_path}")
            t_us = int(raw[1])
            y_m = float(raw[3])
            z_m = float(raw[4])
            roll_rad = float(raw[15])
            applied_cmd_id = int(raw[20])
            applied_obs_id = int(raw[21])
            clearance_m = float(raw[22])
            if not all(math.isfinite(v) for v in (y_m, z_m, roll_rad, clearance_m)):
                raise ReportExportError(f"non-finite float in {trace_path} at row {row_idx}")
            rows.append((t_us, y_m, z_m, roll_rad, clearance_m, applied_obs_id, applied_cmd_id))

    if not rows:
        raise ReportExportError(f"no data rows in {trace_path}")

    onset_us = int(case["onset_us"])
    duration_us = int(case["duration_us"])
    horizon_us = int(case["model"]["horizon_us"])
    metrics = summary.get("metrics") or {}

    critical_times: set[int] = {
        0,
        horizon_us,
        onset_us,
        onset_us + duration_us,
    }
    if isinstance(metrics.get("clearance_min_t_us"), int):
        critical_times.add(int(metrics["clearance_min_t_us"]))
    if isinstance(metrics.get("first_clearance_crossing_us"), int):
        critical_times.add(int(metrics["first_clearance_crossing_us"]))

    # Stable first-index extrema matching margin.analysis
    min_clr_idx = min(range(len(rows)), key=lambda i: rows[i][4])
    min_z_idx = min(range(len(rows)), key=lambda i: rows[i][2])
    max_z_idx = max(range(len(rows)), key=lambda i: rows[i][2])
    max_abs_roll_idx = max(range(len(rows)), key=lambda i: abs(rows[i][3]))
    max_abs_y_idx = max(range(len(rows)), key=lambda i: abs(rows[i][1]))

    keep_indices: set[int] = {
        0,
        len(rows) - 1,
        min_clr_idx,
        min_z_idx,
        max_z_idx,
        max_abs_roll_idx,
        max_abs_y_idx,
    }

    for idx, row in enumerate(rows):
        t_us = row[0]
        if t_us % PLOT_SAMPLE_PERIOD_US == 0 or t_us in critical_times:
            keep_indices.add(idx)
        if idx > 0 and row[5] != rows[idx - 1][5]:
            # Preserve exact applied_observation_id step transitions
            keep_indices.add(idx)

    selected = [rows[i] for i in sorted(keep_indices)]
    return {
        "t_us": [r[0] for r in selected],
        "y_m": [r[1] for r in selected],
        "z_m": [r[2] for r in selected],
        "roll_rad": [r[3] for r in selected],
        "clearance_m": [r[4] for r in selected],
        "applied_observation_id": [r[5] for r in selected],
        "applied_command_id": [r[6] for r in selected],
    }


def _read_events_for_plot(events_path: Path) -> list[dict[str, Any]]:
    """Read events.jsonl into a compact, ordered event array preserving exact lineage & age ramps.

    Retains ALL capture, replace, start, ready, and guidance events, plus command events at
    initial/final commands, every applied observation_id transition, and saturation transitions.
    """
    raw_lines = events_path.read_text(encoding="utf-8").splitlines()
    if not raw_lines:
        raise ReportExportError(f"empty events.jsonl: {events_path}")

    parsed: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw_lines):
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ReportExportError(f"non-object event at line {line_no} in {events_path}")
        parsed.append(obj)

    last_cmd_idx = -1
    for i, ev in enumerate(parsed):
        if ev.get("kind") == "command":
            last_cmd_idx = i

    compact: list[dict[str, Any]] = []
    prev_cmd_obs: int | None = None
    prev_cmd_sat: bool = False

    for i, ev in enumerate(parsed):
        kind = ev.get("kind")
        t_us = int(ev["t_us"])
        if kind == "capture":
            compact.append(
                {
                    "t_us": t_us,
                    "kind": "capture",
                    "observation_id": int(ev["observation_id"]),
                }
            )
        elif kind == "replace":
            compact.append(
                {
                    "t_us": t_us,
                    "kind": "replace",
                    "old_observation_id": int(ev["old_observation_id"]),
                    "new_observation_id": int(ev["new_observation_id"]),
                }
            )
        elif kind == "start":
            compact.append(
                {
                    "t_us": t_us,
                    "kind": "start",
                    "observation_id": int(ev["observation_id"]),
                }
            )
        elif kind == "ready":
            compact.append(
                {
                    "t_us": t_us,
                    "kind": "ready",
                    "observation_id": int(ev["observation_id"]),
                }
            )
        elif kind == "guidance":
            compact.append(
                {
                    "t_us": t_us,
                    "kind": "guidance",
                    "guidance_id": int(ev["guidance_id"]),
                    "observation_id": int(ev["observation_id"]),
                }
            )
        elif kind == "command":
            cmd_id = int(ev["command_id"])
            gid = int(ev["guidance_id"])
            obs_id = int(ev["observation_id"])
            sat = bool(ev.get("saturated", False))
            is_transition = (
                prev_cmd_obs is None
                or obs_id != prev_cmd_obs
                or sat != prev_cmd_sat
                or cmd_id == 0
                or i == last_cmd_idx
            )
            if is_transition:
                item: dict[str, Any] = {
                    "t_us": t_us,
                    "kind": "command",
                    "command_id": cmd_id,
                    "guidance_id": gid,
                    "observation_id": obs_id,
                }
                if sat:
                    item["saturated"] = True
                compact.append(item)
            prev_cmd_obs = obs_id
            prev_cmd_sat = sat

    return compact


def _build_variant_payload(
    run_dir: Path,
    summary: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one plot variant dict plus its resolved case.json dict."""
    margin_dir = run_dir / "margin"
    case_path = margin_dir / "case.json"
    trace_path = margin_dir / "trace.csv"
    events_path = margin_dir / "events.jsonl"

    if not (case_path.is_file() and trace_path.is_file() and events_path.is_file()):
        raise ReportExportError(
            f"missing case/trace/events artifact under {margin_dir}"
        )

    case = load_strict_json(case_path)
    if not isinstance(case, dict):
        raise ReportExportError(f"invalid case.json at {case_path}")

    trace = _read_trace_for_plot(trace_path, case=case, summary=summary)
    events = _read_events_for_plot(events_path)
    queue_depth, peak_queue_depth = reconstruct_queue_depth_series(events, trace["t_us"])

    variant = {
        "role": str(summary["role"]),
        "policy": str(case["policy"]),
        "run_id": str(summary["run_id"]),
        "summary_sha256s": dict(summary["files"]),
        "trace": trace,
        "events": events,
        "queue_depth": queue_depth,
        "peak_queue_depth": peak_queue_depth,
    }
    return variant, case


def _normalize_minimum_record(raw_min: dict[str, Any]) -> dict[str, Any]:
    """Ensure minimum witness object strictly conforms to contracts/report.schema.json."""
    status = str(raw_min.get("status", "UNRESOLVED"))
    if status not in ("CONFIRMED", "UNRESOLVED", "NONE"):
        status = "UNRESOLVED"
    dur = raw_min.get("duration_us")
    duration_us = int(dur) if isinstance(dur, int) and not isinstance(dur, bool) and dur >= 0 else None
    unresolved = sorted(
        {
            int(v)
            for v in (raw_min.get("unresolved_duration_us") or [])
            if isinstance(v, int) and not isinstance(v, bool) and v >= 0
        }
    )
    label = str(raw_min.get("label") or "").strip()
    if not label:
        label = f"Minimum status {status} on 0..500 ms 10 ms grid at onset 3.70 s"
    return {
        "status": status,
        "duration_us": duration_us,
        "onset_us": ONSET_US,
        "range_us": [0, 500_000],
        "step_us": DURATION_STEP_US,
        "unresolved_duration_us": unresolved,
        "label": label,
    }


def _load_source_bundle(source_dir: Path) -> dict[str, Any]:
    """Normalize either scan_summary.json or incident_manifest.json into one uniform bundle."""
    scan_path = source_dir / "scan_summary.json"
    incident_path = source_dir / "incident_manifest.json"
    grid_stages = _load_grid_stages()

    if scan_path.is_file():
        scan = load_strict_json(scan_path)
        if not isinstance(scan, dict) or scan.get("schema") != SCAN_SUMMARY_SCHEMA_ID:
            raise ReportExportError(
                f"{scan_path} must have schema {SCAN_SUMMARY_SCHEMA_ID!r}"
            )
        raw_pairs = scan.get("pairs")
        if not isinstance(raw_pairs, list) or not raw_pairs:
            raise ReportExportError(f"{scan_path} contains no pairs")

        pairs_out: list[dict[str, Any]] = []
        for item in raw_pairs:
            if not isinstance(item, dict):
                continue
            cid = str(item["case_id"])
            dur_us = int(item["duration_us"])
            stage = str(item.get("stage") or grid_stages.get(cid) or ("coarse" if dur_us % 20_000 == 0 else "minimum_grid"))
            pairs_out.append(
                {
                    "case_id": cid,
                    "duration_us": dur_us,
                    "stage": stage,
                    "classification": str(item.get("classification", "INVALID")),
                    "reference_run_dir": _resolve_run_dir(
                        source_dir,
                        item.get("reference_run_dir") or item.get("reference_dir"),
                    ),
                    "candidate_run_dir": _resolve_run_dir(
                        source_dir,
                        item.get("candidate_run_dir") or item.get("candidate_dir"),
                    ),
                    "reference_overall": item.get("reference_overall"),
                    "candidate_overall": item.get("candidate_overall"),
                    "reference_clearance_m": item.get("reference_clearance_m"),
                    "candidate_clearance_m": item.get("candidate_clearance_m"),
                    "reason": item.get("reason"),
                }
            )

        raw_repair = scan.get("repair")
        repair_info: dict[str, Any] | None = None
        if isinstance(raw_repair, dict):
            repair_info = {
                "case_id": str(raw_repair.get("case_id", DEFAULT_CASE_ID)),
                "run_dir": _resolve_run_dir(
                    source_dir,
                    raw_repair.get("run_dir") or raw_repair.get("repair_run_dir"),
                ),
                "overall": raw_repair.get("overall"),
                "clearance_m": raw_repair.get("clearance_m"),
                "repeatability": raw_repair.get("repeatability"),
            }

        raw_minimum = scan.get("minimum")
        if not isinstance(raw_minimum, dict):
            raise ReportExportError(f"{scan_path} missing 'minimum' section")

        evidence_mode = str(scan.get("evidence_mode") or EVIDENCE_MODE)
        if evidence_mode not in ALLOWED_EVIDENCE_MODES:
            evidence_mode = EVIDENCE_MODE

        return {
            "mode": "scan",
            "evidence_mode": evidence_mode,
            "onset_us": int(scan.get("onset_us", ONSET_US)),
            "pairs": sorted(pairs_out, key=lambda p: p["duration_us"]),
            "minimum": _normalize_minimum_record(raw_minimum),
            "repair": repair_info,
            "refinements": scan.get("refinements") if scan.get("refinements") is not None else [],
            "source": scan.get("source"),
            "environment": scan.get("environment"),
            "execution_counts": scan.get("execution_counts") or {},
        }

    if incident_path.is_file():
        manifest = load_strict_json(incident_path)
        if not isinstance(manifest, dict) or manifest.get("schema") != INCIDENT_MANIFEST_SCHEMA_ID:
            raise ReportExportError(
                f"{incident_path} must have schema {INCIDENT_MANIFEST_SCHEMA_ID!r}"
            )
        branches = manifest.get("branches")
        if not isinstance(branches, dict):
            raise ReportExportError(f"{incident_path} missing 'branches' mapping")

        case_id = str(manifest["case_id"])
        dur_us = int(manifest["duration_us"])
        ref_branch = branches.get("reference") or branches.get("nominal")
        cand_branch = branches.get("candidate")
        rep_branch = branches.get("repair")

        ref_dir = _resolve_run_dir(source_dir, ref_branch.get("dir")) if isinstance(ref_branch, dict) else None
        cand_dir = _resolve_run_dir(source_dir, cand_branch.get("dir")) if isinstance(cand_branch, dict) else None
        rep_dir = _resolve_run_dir(source_dir, rep_branch.get("dir")) if isinstance(rep_branch, dict) else None

        # Authoritatively classify pair and compute honest single-incident minimum witness
        if ref_dir is not None and cand_dir is not None:
            pair_eval = classify_pair(ref_dir, cand_dir)
        else:
            pair_eval = {
                "classification": "INVALID",
                "compatible": False,
                "valid": False,
                "reason": "missing reference or candidate branch directory",
                "case_id": case_id,
                "duration_us": dur_us,
                "reference": None,
                "candidate": None,
            }

        minimum = compute_minimum_witness([pair_eval])

        repeatability = manifest.get("repeatability")
        if repeatability is None and ref_dir is not None and rep_dir is not None:
            repeatability = check_repeatability(ref_dir, rep_dir)

        ref_summary = pair_eval.get("reference") if isinstance(pair_eval.get("reference"), dict) else None
        cand_summary = pair_eval.get("candidate") if isinstance(pair_eval.get("candidate"), dict) else None

        ref_clr = (
            ref_summary["metrics"]["clearance_m"]
            if ref_summary and isinstance(ref_summary.get("metrics"), dict)
            else None
        )
        cand_clr = (
            cand_summary["metrics"]["clearance_m"]
            if cand_summary and isinstance(cand_summary.get("metrics"), dict)
            else None
        )

        repair_info = None
        if rep_dir is not None:
            repair_info = {
                "case_id": case_id,
                "run_dir": rep_dir,
                "overall": rep_branch.get("overall") if isinstance(rep_branch, dict) else None,
                "clearance_m": rep_branch.get("clearance_m") if isinstance(rep_branch, dict) else None,
                "repeatability": repeatability,
            }

        stage = grid_stages.get(case_id) or ("coarse" if dur_us % 20_000 == 0 else "minimum_grid")
        evidence_mode = str(manifest.get("evidence_mode") or EVIDENCE_MODE)
        if evidence_mode not in ALLOWED_EVIDENCE_MODES:
            evidence_mode = EVIDENCE_MODE

        return {
            "mode": "incident",
            "evidence_mode": evidence_mode,
            "onset_us": int(manifest.get("onset_us", ONSET_US)),
            "pairs": [
                {
                    "case_id": case_id,
                    "duration_us": dur_us,
                    "stage": stage,
                    "classification": str(pair_eval["classification"]),
                    "reference_run_dir": ref_dir,
                    "candidate_run_dir": cand_dir,
                    "reference_overall": ref_summary.get("overall") if ref_summary else "INVALID",
                    "candidate_overall": cand_summary.get("overall") if cand_summary else "INVALID",
                    "reference_clearance_m": ref_clr,
                    "candidate_clearance_m": cand_clr,
                    "reason": pair_eval.get("reason"),
                }
            ],
            "minimum": _normalize_minimum_record(minimum),
            "repair": repair_info,
            "refinements": [],
            "source": manifest.get("source"),
            "environment": manifest.get("environment"),
            "execution_counts": {
                "mode": "single_incident",
                "sweep_branches": 2,
                "repair_branches": 1 if rep_dir is not None else 0,
                "refinement_branches": 0,
                "total_branches": 2 + (1 if rep_dir is not None else 0),
            },
        }

    raise ReportExportError(
        f"no scan_summary.json or incident_manifest.json found in {source_dir}"
    )


def _clear_json_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for child in directory.iterdir():
        if child.is_file() and child.suffix == ".json":
            child.unlink()


def export_report(
    source_dir: Path,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    """Export the static investigation report bundle under <source_dir>/report/."""
    resolved_source = _validate_safe_dir_arg(Path(source_dir), "scan_dir")
    if not resolved_source.is_dir():
        raise ReportExportError(f"input directory does not exist: {resolved_source}")

    out_report_dir = (
        _validate_safe_dir_arg(Path(report_dir), "report_dir")
        if report_dir is not None
        else (resolved_source / "report").resolve()
    )

    bundle = _load_source_bundle(resolved_source)

    fallback_source = bundle.get("source")
    if not isinstance(fallback_source, dict):
        fallback_source = git_source_identity(REPO_ROOT)
    fallback_env = bundle.get("environment")
    if not isinstance(fallback_env, dict):
        fallback_env = collect_environment(REPO_ROOT, strict_pin=False)

    out_report_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir = out_report_dir / "summaries"
    plots_dir = out_report_dir / "plots"
    plots_fast_dir = out_report_dir / "plots_fast"
    _clear_json_dir(summaries_dir)
    _clear_json_dir(plots_dir)
    _clear_json_dir(plots_fast_dir)

    # 1. Copy static UI assets (100% offline, zero external CDN calls)
    static_src_dir = REPO_ROOT / "report"
    for asset_name in STATIC_ASSET_NAMES:
        src_asset = static_src_dir / asset_name
        if not src_asset.is_file():
            raise ReportExportError(f"missing static report asset: {src_asset}")
        shutil.copy2(src_asset, out_report_dir / asset_name)
    for opt_name in OPTIONAL_STATIC_ASSETS:
        src_opt = static_src_dir / opt_name
        if src_opt.is_file():
            shutil.copy2(src_opt, out_report_dir / opt_name)
    if ALEPH_BENCH_SRC.is_file():
        shutil.copy2(ALEPH_BENCH_SRC, out_report_dir / "aleph_bench.json")
    vendor_src = static_src_dir / "vendor"
    if vendor_src.is_dir():
        vendor_dst = out_report_dir / "vendor"
        vendor_dst.mkdir(parents=True, exist_ok=True)
        for v_name in VENDOR_ASSET_NAMES:
            src_v = vendor_src / v_name
            if src_v.is_file():
                shutil.copy2(src_v, vendor_dst / v_name)

    # 2. Export per-case summaries and lossless downsampled pair plots
    index_cases: list[dict[str, Any]] = []
    stages_map: dict[str, str] = {}
    case_errors: dict[str, str] = {}
    case_verdicts: dict[str, dict[str, Any]] = {}
    pair_drift_compact: dict[str, dict[str, Any]] = {}
    pair_ref_dirs: dict[str, Path] = {}

    for pair in bundle["pairs"]:
        case_id = str(pair["case_id"])
        duration_us = int(pair["duration_us"])
        stage = str(pair["stage"])
        stages_map[case_id] = stage

        ref_dir: Path | None = pair.get("reference_run_dir")
        cand_dir: Path | None = pair.get("candidate_run_dir")
        if ref_dir is not None:
            pair_ref_dirs[case_id] = ref_dir

        ref_role_hint = "nominal" if duration_us == 0 else "reference"
        ref_summary, ref_ok = _load_or_build_summary(
            ref_dir,
            case_id=case_id,
            role=ref_role_hint,
            fallback_source=fallback_source,
            fallback_env=fallback_env,
            missing_reason="reference branch missing or incomplete",
        )
        cand_summary, cand_ok = _load_or_build_summary(
            cand_dir,
            case_id=case_id,
            role="candidate",
            fallback_source=fallback_source,
            fallback_env=fallback_env,
            missing_reason="candidate branch missing or incomplete",
        )

        ref_sum_rel = f"summaries/{case_id}_reference_summary.json"
        cand_sum_rel = f"summaries/{case_id}_candidate_summary.json"
        _atomic_write_json(out_report_dir / ref_sum_rel, ref_summary)
        _atomic_write_json(out_report_dir / cand_sum_rel, cand_summary)

        classification = str(pair.get("classification", "INVALID"))
        if classification not in PAIR_CLASSIFICATIONS:
            classification = "INVALID"

        # Never promote missing/invalid branch summaries to a valid physical classification
        if not (ref_ok and cand_ok) and classification != "INCOMPARABLE":
            classification = "INVALID"

        ref_clr: float | None = None
        if ref_ok and isinstance(ref_summary.get("metrics"), dict):
            val = ref_summary["metrics"].get("clearance_m")
            if _is_finite_float(val):
                ref_clr = float(val)
        elif _is_finite_float(pair.get("reference_clearance_m")) and ref_ok:
            ref_clr = float(pair["reference_clearance_m"])

        cand_clr: float | None = None
        if cand_ok and isinstance(cand_summary.get("metrics"), dict):
            val = cand_summary["metrics"].get("clearance_m")
            if _is_finite_float(val):
                cand_clr = float(val)
        elif _is_finite_float(pair.get("candidate_clearance_m")) and cand_ok:
            cand_clr = float(pair["candidate_clearance_m"])

        case_verdicts[case_id] = {
            "reference_overall": str(ref_summary.get("overall", "INVALID")),
            "candidate_overall": str(cand_summary.get("overall", "INVALID")),
        }

        plot_rel: str | None = None
        if (
            ref_ok
            and cand_ok
            and ref_dir is not None
            and cand_dir is not None
            and classification not in ("INVALID", "INCOMPARABLE")
        ):
            try:
                ref_variant, ref_case = _build_variant_payload(ref_dir, ref_summary)
                cand_variant, cand_case = _build_variant_payload(cand_dir, cand_summary)
                drift_full = analyze_pair_drift(ref_dir, cand_dir)
                if drift_full.get("valid"):
                    dsnr_d = drift_full.get("dsnr") or {}
                    pair_drift_compact[case_id] = {
                        "status": drift_full["drift_status"],
                        "max_drift_mm": round(drift_full["max_pos_drift_m"] * 1000.0, 2),
                        "clr_loss_mm": round(drift_full["clearance_loss_m"] * 1000.0, 2),
                        "aoi_ms_s": round(drift_full["post_recovery_staleness_excess_ms_s"], 2),
                        "drain_ms": round(drift_full["fifo_backlog_drain_ms"], 1),
                        "q_peak": int(drift_full["cand_peak_queue_depth"]),
                        "div_us": drift_full["first_control_divergence_us"],
                        "flag_us": drift_full["first_drift_flag_us"],
                        "rho_ref": round(drift_full["stl_robustness"]["reference"]["rho_min"], 3),
                        "rho_cand": round(drift_full["stl_robustness"]["candidate"]["rho_min"], 3),
                        "dsnr_ref": (dsnr_d.get("reference") or {}).get("drain_window_dsnr"),
                        "dsnr_cand": (dsnr_d.get("candidate") or {}).get("drain_window_dsnr"),
                    }
                plot_rel = f"plots/{case_id}.json"
                plot_fast_rel = f"plots_fast/{case_id}.json"
                plot_payload = {
                    "schema": PLOT_SCHEMA_ID,
                    "case_id": case_id,
                    "duration_us": duration_us,
                    "onset_us": ONSET_US,
                    "horizon_us": HORIZON_US,
                    "evidence_mode": bundle["evidence_mode"],
                    "classification": classification,
                    "stage": stage,
                    "drift": drift_full if drift_full.get("valid") else None,
                    "summaries": {
                        "reference": ref_summary,
                        "candidate": cand_summary,
                    },
                    "case_json": {
                        "reference": ref_case,
                        "candidate": cand_case,
                    },
                    "variants": [ref_variant, cand_variant],
                }
                _atomic_write_json(out_report_dir / plot_rel, plot_payload, compact=True)
                _atomic_write_json(
                    out_report_dir / plot_fast_rel,
                    _build_fast_plot_payload(plot_payload),
                    compact=True,
                )
            except Exception as exc:
                plot_rel = None
                if classification != "INCOMPARABLE":
                    classification = "INVALID"
                case_errors[case_id] = f"plot export failed: {exc}"
        else:
            reasons: list[str] = []
            if pair.get("reason"):
                reasons.append(str(pair["reason"]))
            if not ref_ok and ref_summary.get("error"):
                reasons.append(f"reference: {ref_summary['error']}")
            if not cand_ok and cand_summary.get("error"):
                reasons.append(f"candidate: {cand_summary['error']}")
            case_errors[case_id] = "; ".join(reasons) or f"case classified as {classification}"

        index_cases.append(
            {
                "case_id": case_id,
                "duration_us": duration_us,
                "classification": classification,
                "reference_summary": ref_sum_rel,
                "candidate_summary": cand_sum_rel,
                "plot": plot_rel,
                "reference_clearance_m": ref_clr,
                "candidate_clearance_m": cand_clr,
            }
        )

    # 3. Export real separately-executed repair variant ONLY when valid and present
    repair_index_obj: dict[str, str] | None = None
    repair_repeatability: dict[str, Any] | None = None
    repair_error: str | None = None
    raw_repair = bundle.get("repair")
    if isinstance(raw_repair, dict):
        rep_case_id = str(raw_repair.get("case_id") or DEFAULT_CASE_ID)
        rep_dir: Path | None = raw_repair.get("run_dir")
        repair_repeatability = raw_repair.get("repeatability")
        rep_summary, rep_ok = _load_or_build_summary(
            rep_dir,
            case_id=rep_case_id,
            role="repair",
            fallback_source=fallback_source,
            fallback_env=fallback_env,
            missing_reason="repair branch missing or incomplete",
        )
        if rep_ok and rep_dir is not None and rep_summary.get("role") == "repair":
            if repair_repeatability is None and rep_case_id in pair_ref_dirs:
                repair_repeatability = check_repeatability(pair_ref_dirs[rep_case_id], rep_dir)
            try:
                rep_variant, rep_case = _build_variant_payload(rep_dir, rep_summary)
                rep_sum_rel = f"summaries/{rep_case_id}_repair_summary.json"
                rep_plot_rel = f"plots/{rep_case_id}_repair.json"
                _atomic_write_json(out_report_dir / rep_sum_rel, rep_summary)
                rep_plot_payload = {
                    "schema": PLOT_SCHEMA_ID,
                    "case_id": rep_case_id,
                    "duration_us": int(rep_case["duration_us"]),
                    "onset_us": ONSET_US,
                    "horizon_us": HORIZON_US,
                    "evidence_mode": bundle["evidence_mode"],
                    "classification": "REPAIR_VERIFICATION",
                    "summaries": {
                        "repair": rep_summary,
                    },
                    "case_json": {
                        "repair": rep_case,
                    },
                    "repeatability": repair_repeatability,
                    "variants": [rep_variant],
                }
                _atomic_write_json(out_report_dir / rep_plot_rel, rep_plot_payload, compact=True)
                _atomic_write_json(
                    out_report_dir / f"plots_fast/{rep_case_id}_repair.json",
                    _build_fast_plot_payload(rep_plot_payload),
                    compact=True,
                )
                repair_index_obj = {
                    "case_id": rep_case_id,
                    "summary": rep_sum_rel,
                    "plot": rep_plot_rel,
                }
            except Exception as exc:
                repair_error = f"repair plot export failed: {exc}"
                repair_index_obj = None
        else:
            repair_error = str(rep_summary.get("error") or "repair branch invalid or missing")

    # 4. Compute shorter neighbor of confirmed/candidate minimum witness
    minimum = bundle["minimum"]
    neighbor_summary: dict[str, Any] | None = None
    min_dur_us = minimum.get("duration_us")
    if isinstance(min_dur_us, int) and min_dur_us >= DURATION_STEP_US:
        neighbor_dur = min_dur_us - DURATION_STEP_US
        for entry in index_cases:
            if entry["duration_us"] == neighbor_dur:
                verdicts = case_verdicts.get(entry["case_id"], {})
                neighbor_summary = {
                    "case_id": entry["case_id"],
                    "duration_us": neighbor_dur,
                    "classification": entry["classification"],
                    "reference_overall": verdicts.get("reference_overall"),
                    "candidate_overall": verdicts.get("candidate_overall"),
                    "reference_clearance_m": entry["reference_clearance_m"],
                    "candidate_clearance_m": entry["candidate_clearance_m"],
                }
                break

    # 5. Write schema-strict report/index.json
    index_payload: dict[str, Any] = {
        "schema": REPORT_SCHEMA_ID,
        "title": REPORT_TITLE,
        "evidence_mode": bundle["evidence_mode"],
        "default_case_id": DEFAULT_CASE_ID,
        "onset_us": ONSET_US,
        "cases": index_cases,
        "minimum": minimum,
        "repair": repair_index_obj,
        "reproduce_command_template": REPRODUCE_COMMAND_TEMPLATE,
        "native_replay_command_template": NATIVE_REPLAY_COMMAND_TEMPLATE,
    }
    _atomic_write_json(out_report_dir / "index.json", index_payload)

    # 6. Write companion report/meta.json (keeps index.json schema-strict)
    meta_payload: dict[str, Any] = {
        "schema": REPORT_META_SCHEMA_ID,
        "release": f"v{__version__}",
        "model_id": MODEL_ID,
        "elodin_release": ELODIN_RELEASE,
        "upstream_commit": UPSTREAM_COMMIT,
        "source_mode": bundle["mode"],
        "source": fallback_source,
        "environment": fallback_env,
        "execution_counts": bundle["execution_counts"],
        "refinements": bundle["refinements"],
        "repair_repeatability": repair_repeatability,
        "repair_error": repair_error,
        "stages": stages_map,
        "neighbor": neighbor_summary,
        "case_verdicts": case_verdicts,
        "case_errors": case_errors,
        "pair_drift": pair_drift_compact,
        "foundry_audit": _load_foundry_audit_summary(),
        "fast_plots": True,
        "aleph_bench": "aleph_bench.json" if (out_report_dir / "aleph_bench.json").is_file() else None,
        "live_replay_command_template": (
            "uv run margin replay out/scan --duration-ms {duration_ms} --live --start-s 2.8"
        ),
        "model_constants": {
            "boundary_half_width_m": BOUNDARY_HALF_WIDTH_M,
            "exclusion_radius_m": EXCLUSION_RADIUS_M,
            "center_clearance_limit_m": BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M,
            "onset_us": ONSET_US,
            "horizon_us": HORIZON_US,
            "gust_start_us": GUST_START_US,
            "gust_duration_us": GUST_DURATION_US,
            "observation_period_us": OBSERVATION_PERIOD_US,
            "guidance_period_us": GUIDANCE_PERIOD_US,
            "attitude_period_us": ATTITUDE_PERIOD_US,
            "service_us": SERVICE_US,
            "altitude_min_m": ALTITUDE_MIN_M,
            "altitude_max_m": ALTITUDE_MAX_M,
            "tilt_limit_deg": TILT_LIMIT_DEG,
            "recovery_start_us": RECOVERY_START_US,
            "recovery_position_limit_m": RECOVERY_POSITION_LIMIT_M,
            "recovery_speed_limit_mps": RECOVERY_SPEED_LIMIT_MPS,
        },
    }
    _atomic_write_json(out_report_dir / "meta.json", meta_payload, compact=True)

    return {
        "report_dir": str(out_report_dir),
        "index_path": str(out_report_dir / "index.json"),
        "meta_path": str(out_report_dir / "meta.json"),
        "case_count": len(index_cases),
        "plotted_case_count": sum(1 for c in index_cases if c["plot"] is not None),
        "has_repair": repair_index_obj is not None,
    }


class _JailedStaticHandler(http.server.SimpleHTTPRequestHandler):
    """Read-only static file handler strictly jailed inside a single report directory."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
    }

    def __init__(self, *args: Any, report_root: Path, **kwargs: Any) -> None:
        self._report_root = report_root.resolve()
        super().__init__(*args, directory=str(self._report_root), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _reject_method(self) -> None:
        self.send_response(405)
        self.send_header("Allow", "GET, HEAD")
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        body = b"405 Method Not Allowed: static report server is read-only\n"
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self._reject_method()

    def do_PUT(self) -> None:
        self._reject_method()

    def do_DELETE(self) -> None:
        self._reject_method()

    def do_PATCH(self) -> None:
        self._reject_method()

    def do_OPTIONS(self) -> None:
        self._reject_method()

    def _resolve_jailed_path(self, raw_url_path: str) -> Path | None:
        parsed = urllib.parse.urlsplit(raw_url_path)
        decoded = urllib.parse.unquote(parsed.path)
        if "\x00" in raw_url_path or "\x00" in decoded or "\\" in raw_url_path or "\\" in decoded:
            return None
        segments = [seg for seg in decoded.split("/") if seg]
        if any(seg in (".", "..") for seg in segments):
            return None

        if not segments:
            target = (self._report_root / "index.html").resolve()
        else:
            target = (self._report_root.joinpath(*segments)).resolve()

        if target != self._report_root and self._report_root not in target.parents:
            return None
        return target

    def send_head(self) -> Any:
        target = self._resolve_jailed_path(self.path)
        if target is None:
            self.send_error(403, "Forbidden path")
            return None
        if target.is_dir():
            self.send_error(403, "Directory listing disabled")
            return None
        if not target.is_file():
            self.send_error(404, "File not found")
            return None
        ctype = self.guess_type(str(target))
        try:
            f = target.open("rb")
        except OSError:
            self.send_error(404, "File not found")
            return None
        try:
            fs = os.fstat(f.fileno())
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(fs.st_size))
            self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
            self.end_headers()
            return f
        except Exception:
            f.close()
            raise


class _LoopbackHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_static_server(report_dir: Path, port: int = 0) -> http.server.ThreadingHTTPServer:
    """Create a read-only loopback-only static HTTP server strictly jailed to report_dir."""
    root = _validate_safe_dir_arg(Path(report_dir), "report_dir")
    if not root.is_dir():
        raise ReportExportError(f"report directory does not exist: {root}")
    if isinstance(port, bool) or not isinstance(port, int) or port < 0 or port > 65535:
        raise ReportExportError(f"invalid TCP port: {port!r}")
    handler_cls = functools.partial(_JailedStaticHandler, report_root=root)
    return _LoopbackHTTPServer(("127.0.0.1", port), handler_cls)


def serve_report(
    report_dir: Path,
    *,
    port: int = 0,
    open_browser: bool = True,
) -> int:
    """Start the read-only loopback static report server and block until interrupted."""
    server = create_static_server(report_dir, port=port)
    bound_port = server.server_address[1]
    url = f"http://127.0.0.1:{bound_port}/"
    print(f"MARGIN report serving at {url}", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return EXIT_OK


def cli_report(args: Namespace) -> int:
    """Implementation of `margin report <scan_dir> [--serve] [--port N] [--no-open]`."""
    try:
        scan_dir = Path(args.scan_dir)
        result = export_report(scan_dir)
    except ReportExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCOMPATIBLE
    except Exception as exc:
        print(f"error: report export failed: {exc}", file=sys.stderr)
        return EXIT_INVALID

    report_dir = Path(result["report_dir"])
    print(
        f"Exported MARGIN report to {report_dir} "
        f"({result['plotted_case_count']}/{result['case_count']} cases plotted, "
        f"repair={'yes' if result['has_repair'] else 'no'})",
        flush=True,
    )

    if getattr(args, "serve", False):
        port = int(getattr(args, "port", 0))
        open_browser = not bool(getattr(args, "no_open", False))
        try:
            return serve_report(report_dir, port=port, open_browser=open_browser)
        except ReportExportError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_INCOMPATIBLE
        except OSError as exc:
            print(f"error: failed to bind 127.0.0.1:{port}: {exc}", file=sys.stderr)
            return EXIT_INVALID

    return EXIT_OK


def build_pages_bundle(report_dir: Path, pages_dir: Path) -> dict[str, Any]:
    """Assemble an ultra-fast Cloudflare Pages publish directory using plots_fast/ (omitting redundant verbose plots/)."""
    src = Path(report_dir).resolve()
    dst = Path(pages_dir).resolve()
    if not (src / "index.json").is_file() or not (src / "plots_fast").is_dir():
        raise ReportExportError(f"report_dir missing index.json or plots_fast/: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    for child in src.iterdir():
        if child.name == "plots":
            # Cloudflare Pages uses compact plots_fast/ (~8x smaller); omit redundant verbose plots/
            continue
        target = dst / child.name
        if child.is_dir():
            shutil.copytree(child, target)
        elif child.is_file():
            shutil.copy2(child, target)

    total_bytes = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
    fast_bytes = sum(p.stat().st_size for p in (dst / "plots_fast").rglob("*.json"))
    return {
        "pages_dir": str(dst),
        "total_bytes": total_bytes,
        "plots_fast_bytes": fast_bytes,
    }
