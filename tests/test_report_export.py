"""Verification tests for static report export, schema strictness, extrema, budgets, and server."""

from __future__ import annotations

import copy
import http.client
import json
import shutil
import tempfile
import threading
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from margin.analysis import load_strict_json
from margin.model import HORIZON_US, ONSET_US
from margin.report import (
    EXIT_INCOMPATIBLE,
    EXIT_OK,
    NATIVE_REPLAY_COMMAND_TEMPLATE,
    REPRODUCE_COMMAND_TEMPLATE,
    cli_report,
    create_static_server,
    export_report,
)
from margin.run import cli_run
from margin.runtime import REPO_ROOT

REPORT_SCHEMA = load_strict_json(REPO_ROOT / "contracts" / "report.schema.json")
SUMMARY_SCHEMA = load_strict_json(REPO_ROOT / "contracts" / "summary.schema.json")
REPORT_VALIDATOR = Draft202012Validator(REPORT_SCHEMA)
SUMMARY_VALIDATOR = Draft202012Validator(SUMMARY_SCHEMA)

_CACHED_INCIDENT_DIR: Path | None = None


def _get_real_incident_dir() -> Path:
    global _CACHED_INCIDENT_DIR
    existing = REPO_ROOT / "out" / "incident"
    if (existing / "incident_manifest.json").is_file():
        return existing
    if _CACHED_INCIDENT_DIR is None or not (_CACHED_INCIDENT_DIR / "incident_manifest.json").is_file():
        tmp_inc = Path(tempfile.mkdtemp(prefix="margin_report_test_inc_")) / "incident"
        rc = cli_run(Namespace(duration_ms=500, out=tmp_inc, dt_us=2000))
        assert rc == EXIT_OK
        _CACHED_INCIDENT_DIR = tmp_inc
    return _CACHED_INCIDENT_DIR

INITIAL_UI_BUDGET_BYTES = 300 * 1024  # 300 KiB
PAIR_PLOT_BUDGET_BYTES = 1024 * 1024  # 1 MiB


def _clone_run_branch(
    src_branch: Path,
    dst_branch: Path,
    *,
    case_id: str,
    duration_us: int,
    role: str,
    policy: str,
    overall: str | None = None,
    clearance_m: float | None = None,
) -> Path:
    """Create a synthetic run branch directory cloned from real out/incident evidence."""
    dst_margin = dst_branch / "margin"
    dst_margin.mkdir(parents=True, exist_ok=True)
    for fname in ("case.json", "trace.csv", "events.jsonl", "summary.json"):
        shutil.copy2(src_branch / "margin" / fname, dst_margin / fname)

    case = load_strict_json(dst_margin / "case.json")
    case["case_id"] = case_id
    case["duration_us"] = duration_us
    case["role"] = role
    case["policy"] = policy
    case["run_id"] = f"{case_id}-{role}-h2000-a00"
    (dst_margin / "case.json").write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")

    summary = load_strict_json(dst_margin / "summary.json")
    summary["case_id"] = case_id
    summary["role"] = role
    summary["run_id"] = case["run_id"]
    if overall is not None:
        summary["overall"] = overall
        summary["pass"] = overall == "PASS"
        if summary.get("requirements") and overall == "PASS":
            for req in summary["requirements"].values():
                req["verdict"] = "PASS"
                if req["value"] < 0:
                    req["value"] = 0.05
        elif summary.get("requirements") and overall == "FAIL":
            summary["requirements"]["clearance"]["verdict"] = "FAIL"
            summary["requirements"]["clearance"]["value"] = -0.05
    if clearance_m is not None and summary.get("metrics"):
        summary["metrics"]["clearance_m"] = clearance_m
        if summary.get("requirements"):
            summary["requirements"]["clearance"]["value"] = clearance_m
            summary["requirements"]["clearance"]["verdict"] = "PASS" if clearance_m > 0.002 else "FAIL"
    (dst_margin / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return dst_branch


def _assert_relative_inside_report(rel_path: str, report_dir: Path) -> Path:
    assert not rel_path.startswith("/"), f"absolute path forbidden: {rel_path}"
    assert ".." not in Path(rel_path).parts, f"path traversal forbidden: {rel_path}"
    resolved = (report_dir / rel_path).resolve()
    root = report_dir.resolve()
    assert resolved == root or root in resolved.parents
    assert resolved.is_file(), f"referenced file missing: {resolved}"
    return resolved


def test_static_assets_are_100_percent_offline() -> None:
    """Plain HTML/CSS/JS/SVG assets must contain zero external CDN links or npm deps."""
    report_src = REPO_ROOT / "report"
    for name in ("index.html", "style.css", "app.js"):
        text = (report_src / name).read_text(encoding="utf-8")
        cleaned = text.lower().replace("http://www.w3.org/2000/svg", "")
        assert "https://" not in cleaned, f"external HTTPS reference found in {name}"
        assert "http://" not in cleaned, f"external HTTP reference found in {name}"
        assert "cdn." not in cleaned, f"CDN reference found in {name}"


def test_export_from_real_incident_schema_extrema_and_budgets(tmp_path: Path) -> None:
    """Export real out/incident, strictly validate schemas, exact extrema, lineage, and size budgets."""
    incident_dir = _get_real_incident_dir()
    assert (incident_dir / "incident_manifest.json").is_file()
    report_dir = tmp_path / "incident_report"
    result = export_report(incident_dir, report_dir=report_dir)

    assert result["case_count"] == 1
    assert result["plotted_case_count"] == 1
    assert result["has_repair"] is True

    index = load_strict_json(report_dir / "index.json")
    Draft202012Validator.check_schema(REPORT_SCHEMA)
    REPORT_VALIDATOR.validate(index)

    assert index["schema"] == "margin.recovery.report.v2"
    assert index["evidence_mode"] == "modeled_timing"
    assert index["default_case_id"] == "d0500"
    assert index["onset_us"] == ONSET_US
    assert index["reproduce_command_template"] == REPRODUCE_COMMAND_TEMPLATE
    assert index["native_replay_command_template"] == NATIVE_REPLAY_COMMAND_TEMPLATE

    # Single-incident export must honestly report UNRESOLVED minimum (50 untested lower grid points)
    assert index["minimum"]["status"] == "UNRESOLVED"
    assert index["minimum"]["duration_us"] == 500_000
    assert len(index["minimum"]["unresolved_duration_us"]) == 50

    assert len(index["cases"]) == 1
    case_entry = index["cases"][0]
    assert case_entry["case_id"] == "d0500"
    assert case_entry["classification"] == "CLEARANCE_REGRESSION"
    assert case_entry["plot"] == "plots/d0500.json"

    ref_sum_path = _assert_relative_inside_report(case_entry["reference_summary"], report_dir)
    cand_sum_path = _assert_relative_inside_report(case_entry["candidate_summary"], report_dir)
    plot_path = _assert_relative_inside_report(case_entry["plot"], report_dir)

    ref_sum = load_strict_json(ref_sum_path)
    cand_sum = load_strict_json(cand_sum_path)
    SUMMARY_VALIDATOR.validate(ref_sum)
    SUMMARY_VALIDATOR.validate(cand_sum)

    # Real separate repair must be present and distinct from reference
    assert index["repair"] is not None
    assert index["repair"]["case_id"] == "d0500"
    rep_sum_path = _assert_relative_inside_report(index["repair"]["summary"], report_dir)
    rep_plot_path = _assert_relative_inside_report(index["repair"]["plot"], report_dir)
    rep_sum = load_strict_json(rep_sum_path)
    SUMMARY_VALIDATOR.validate(rep_sum)
    assert rep_sum["role"] == "repair"
    assert rep_sum["run_id"] != ref_sum["run_id"]

    # Verify meta.json companion fields
    meta = load_strict_json(report_dir / "meta.json")
    assert meta["schema"] == "margin.recovery.report_meta.v2"
    assert meta["model_constants"]["boundary_half_width_m"] == 0.75
    assert meta["model_constants"]["exclusion_radius_m"] == 0.18
    assert meta["model_constants"]["onset_us"] == ONSET_US
    assert meta["model_constants"]["horizon_us"] == HORIZON_US
    assert meta["repair_repeatability"]["passed"] is True
    assert meta["stages"]["d0500"] == "coarse"

    # Verify exact full-data extrema & step-edge survival in downsampled plot JSON
    plot = load_strict_json(plot_path)
    assert plot["schema"] == "margin.recovery.plot.v2"
    assert plot["case_id"] == "d0500"
    assert plot["duration_us"] == 500_000
    assert plot["onset_us"] == ONSET_US
    assert plot["horizon_us"] == HORIZON_US
    assert plot["evidence_mode"] == "modeled_timing"
    assert plot["classification"] == "CLEARANCE_REGRESSION"
    assert "case_json" in plot and "candidate" in plot["case_json"]
    assert len(plot["variants"]) == 2

    expected_trace_keys = {
        "t_us",
        "y_m",
        "z_m",
        "roll_rad",
        "clearance_m",
        "applied_observation_id",
        "applied_command_id",
    }
    for variant in plot["variants"]:
        role = variant["role"]
        tr = variant["trace"]
        assert set(tr.keys()) == expected_trace_keys
        n = len(tr["t_us"])
        assert n > 1200
        for arr in tr.values():
            assert len(arr) == n
        assert tr["t_us"] == sorted(set(tr["t_us"]))
        assert tr["t_us"][0] == 0
        assert tr["t_us"][-1] == HORIZON_US
        assert ONSET_US in tr["t_us"]
        assert (ONSET_US + 500_000) in tr["t_us"]

        authoritative = plot["summaries"]["reference" if role == "reference" else "candidate"]
        m = authoritative["metrics"]

        # Exact extrema survival (0.0 error!)
        min_clr = min(tr["clearance_m"])
        min_idx = tr["clearance_m"].index(min_clr)
        assert min_clr == m["clearance_m"]
        assert tr["t_us"][min_idx] == m["clearance_min_t_us"]
        assert min(tr["z_m"]) == m["min_z_m"]
        assert max(tr["z_m"]) == m["max_z_m"]
        assert max(abs(x) for x in tr["roll_rad"]) == m["max_abs_roll_rad"]
        assert max(abs(x) for x in tr["y_m"]) == m["max_abs_y_m"]

        if m["first_clearance_crossing_us"] is not None:
            assert m["first_clearance_crossing_us"] in tr["t_us"]
            fc_idx = tr["t_us"].index(m["first_clearance_crossing_us"])
            assert tr["clearance_m"][fc_idx] < 0.0

        # Verify events preserve exact lineage at worst excursion (5.214 s -> obs 260, cap 5.200 s = 14 ms old)
        events = variant["events"]
        assert len(events) > 1000
        captures = {e["observation_id"]: e["t_us"] for e in events if e["kind"] == "capture"}
        guidances = {e["guidance_id"]: e for e in events if e["kind"] == "guidance"}
        assert len(captures) == 600
        assert len(guidances) == 1200
        if role == "candidate":
            assert m["clearance_min_t_us"] == 5_214_000
            assert m["first_clearance_crossing_us"] == 4_982_000
            assert tr["applied_command_id"][min_idx] == 1303
            assert tr["applied_observation_id"][min_idx] == 260
            assert guidances[521]["observation_id"] == 260
            assert captures[260] == 5_200_000
            assert (5_214_000 - captures[260]) == 14_000  # 14 ms old at worst excursion!

    # Repair plot has exactly 1 real repair variant
    rep_plot = load_strict_json(rep_plot_path)
    assert rep_plot["schema"] == "margin.recovery.plot.v2"
    assert len(rep_plot["variants"]) == 1
    assert rep_plot["variants"][0]["role"] == "repair"
    assert rep_plot["variants"][0]["policy"] == "latest"

    # Measure strict size budgets
    initial_bytes = sum(
        (report_dir / name).stat().st_size
        for name in ("index.html", "style.css", "app.js", "index.json", "meta.json")
    )
    pair_plot_bytes = plot_path.stat().st_size
    repair_plot_bytes = rep_plot_path.stat().st_size
    assert initial_bytes < INITIAL_UI_BUDGET_BYTES, f"initial UI assets {initial_bytes} >= 300 KiB"
    assert pair_plot_bytes < PAIR_PLOT_BUDGET_BYTES, f"pair plot {pair_plot_bytes} >= 1 MiB"
    assert repair_plot_bytes < PAIR_PLOT_BUDGET_BYTES, f"repair plot {repair_plot_bytes} >= 1 MiB"


def test_export_synthetic_multicase_scan_unresolved_and_confirmed_minimum(tmp_path: Path) -> None:
    """Verify multi-case scan export across BOTH_PASS, CLEARANCE_REGRESSION, BOTH_FAIL, INVALID, UNRESOLVED, CONFIRMED."""
    incident_dir = _get_real_incident_dir()
    ref_src = incident_dir / "reference"
    cand_src = incident_dir / "candidate"
    rep_src = incident_dir / "repair"
    ref_sum_base = load_strict_json(ref_src / "margin" / "summary.json")

    # 1. Fixture A: Mixed outcomes including INVALID (missing branch -> plot: null) & UNRESOLVED minimum
    scan_a = tmp_path / "scan_unresolved"
    scan_a.mkdir()

    b_0000_r = _clone_run_branch(ref_src, scan_a / "runs/d0000_ref", case_id="d0000", duration_us=0, role="nominal", policy="latest", overall="PASS", clearance_m=0.35)
    b_0000_c = _clone_run_branch(ref_src, scan_a / "runs/d0000_cand", case_id="d0000", duration_us=0, role="candidate", policy="fifo", overall="PASS", clearance_m=0.35)

    b_0460_r = _clone_run_branch(ref_src, scan_a / "runs/d0460_ref", case_id="d0460", duration_us=460_000, role="reference", policy="latest", overall="PASS", clearance_m=0.12)
    b_0460_c = _clone_run_branch(ref_src, scan_a / "runs/d0460_cand", case_id="d0460", duration_us=460_000, role="candidate", policy="fifo", overall="PASS", clearance_m=0.015)

    b_0470_r = _clone_run_branch(ref_src, scan_a / "runs/d0470_ref", case_id="d0470", duration_us=470_000, role="reference", policy="latest", overall="PASS", clearance_m=0.118)
    b_0470_c = _clone_run_branch(cand_src, scan_a / "runs/d0470_cand", case_id="d0470", duration_us=470_000, role="candidate", policy="fifo", overall="FAIL", clearance_m=-0.012)

    b_0500_r = _clone_run_branch(ref_src, scan_a / "runs/d0500_ref", case_id="d0500", duration_us=500_000, role="reference", policy="latest")
    b_0500_c = _clone_run_branch(cand_src, scan_a / "runs/d0500_cand", case_id="d0500", duration_us=500_000, role="candidate", policy="fifo")
    b_0500_rep = _clone_run_branch(rep_src, scan_a / "runs/d0500_rep", case_id="d0500", duration_us=500_000, role="repair", policy="latest")

    b_0700_r = _clone_run_branch(cand_src, scan_a / "runs/d0700_ref", case_id="d0700", duration_us=700_000, role="reference", policy="latest", overall="FAIL", clearance_m=-0.04)
    b_0700_c = _clone_run_branch(cand_src, scan_a / "runs/d0700_cand", case_id="d0700", duration_us=700_000, role="candidate", policy="fifo", overall="FAIL", clearance_m=-0.22)

    scan_summary_a: dict[str, Any] = {
        "schema": "margin.recovery.scan.v2",
        "evidence_mode": "modeled_timing",
        "onset_us": ONSET_US,
        "pairs": [
            {
                "case_id": "d0000",
                "duration_us": 0,
                "stage": "coarse",
                "classification": "BOTH_PASS",
                "reference_run_dir": str(b_0000_r.relative_to(scan_a)),
                "candidate_run_dir": str(b_0000_c.relative_to(scan_a)),
                "reference_overall": "PASS",
                "candidate_overall": "PASS",
                "reference_clearance_m": 0.35,
                "candidate_clearance_m": 0.35,
            },
            {
                "case_id": "d0300",
                "duration_us": 300_000,
                "stage": "coarse",
                "classification": "INVALID",
                "reference_run_dir": "runs/d0300_missing_ref",
                "candidate_run_dir": "runs/d0300_missing_cand",
                "reference_overall": "INVALID",
                "candidate_overall": "INVALID",
                "reference_clearance_m": None,
                "candidate_clearance_m": None,
            },
            {
                "case_id": "d0460",
                "duration_us": 460_000,
                "stage": "coarse",
                "classification": "BOTH_PASS",
                "reference_run_dir": str(b_0460_r.relative_to(scan_a)),
                "candidate_run_dir": str(b_0460_c.relative_to(scan_a)),
                "reference_overall": "PASS",
                "candidate_overall": "PASS",
                "reference_clearance_m": 0.12,
                "candidate_clearance_m": 0.015,
            },
            {
                "case_id": "d0470",
                "duration_us": 470_000,
                "stage": "minimum_grid",
                "classification": "CLEARANCE_REGRESSION",
                "reference_run_dir": str(b_0470_r.relative_to(scan_a)),
                "candidate_run_dir": str(b_0470_c.relative_to(scan_a)),
                "reference_overall": "PASS",
                "candidate_overall": "FAIL",
                "reference_clearance_m": 0.118,
                "candidate_clearance_m": -0.012,
            },
            {
                "case_id": "d0500",
                "duration_us": 500_000,
                "stage": "coarse",
                "classification": "CLEARANCE_REGRESSION",
                "reference_run_dir": str(b_0500_r.relative_to(scan_a)),
                "candidate_run_dir": str(b_0500_c.relative_to(scan_a)),
                "reference_overall": "PASS",
                "candidate_overall": "FAIL",
                "reference_clearance_m": 0.11654581543404302,
                "candidate_clearance_m": -0.09322650616722827,
            },
            {
                "case_id": "d0700",
                "duration_us": 700_000,
                "stage": "coarse",
                "classification": "BOTH_FAIL",
                "reference_run_dir": str(b_0700_r.relative_to(scan_a)),
                "candidate_run_dir": str(b_0700_c.relative_to(scan_a)),
                "reference_overall": "FAIL",
                "candidate_overall": "FAIL",
                "reference_clearance_m": -0.04,
                "candidate_clearance_m": -0.22,
            },
        ],
        "minimum": {
            "status": "UNRESOLVED",
            "duration_us": 470_000,
            "onset_us": ONSET_US,
            "range_us": [0, 500_000],
            "step_us": 10_000,
            "unresolved_duration_us": [300_000],
            "label": "Smallest confirmed witness 470 ms; minimum unresolved (gap: 300 ms)",
        },
        "repair": {
            "case_id": "d0500",
            "run_dir": str(b_0500_rep.relative_to(scan_a)),
            "overall": "PASS",
            "clearance_m": 0.11654581543404302,
            "repeatability": {"passed": True, "max_pos_diff_m": 0.0, "max_vel_diff_mps": 0.0, "max_roll_diff_rad": 0.0},
        },
        "refinements": [
            {"case_id": "d0000", "passed": True, "clearance_diff_m": 0.0001},
            {"case_id": "d0500", "passed": True, "clearance_diff_m": 0.0002},
        ],
        "source": copy.deepcopy(ref_sum_base["source"]),
        "environment": copy.deepcopy(ref_sum_base["environment"]),
        "execution_counts": {"sweep_branches": 12, "repair_branches": 1, "refinement_branches": 2, "total_branches": 15},
    }
    (scan_a / "scan_summary.json").write_text(
        json.dumps(scan_summary_a, indent=2) + "\n", encoding="utf-8"
    )

    res_a = export_report(scan_a)
    rdir_a = Path(res_a["report_dir"])
    index_a = load_strict_json(rdir_a / "index.json")
    REPORT_VALIDATOR.validate(index_a)

    assert res_a["case_count"] == 6
    assert res_a["plotted_case_count"] == 5  # d0300 is INVALID -> plot: null!
    by_id_a = {c["case_id"]: c for c in index_a["cases"]}

    # INVALID case MUST NOT be silently omitted; must have plot=None and valid INVALID summary files!
    assert "d0300" in by_id_a
    assert by_id_a["d0300"]["classification"] == "INVALID"
    assert by_id_a["d0300"]["plot"] is None
    assert by_id_a["d0300"]["reference_clearance_m"] is None
    assert by_id_a["d0300"]["candidate_clearance_m"] is None
    inv_ref = load_strict_json(_assert_relative_inside_report(by_id_a["d0300"]["reference_summary"], rdir_a))
    inv_cand = load_strict_json(_assert_relative_inside_report(by_id_a["d0300"]["candidate_summary"], rdir_a))
    SUMMARY_VALIDATOR.validate(inv_ref)
    SUMMARY_VALIDATOR.validate(inv_cand)
    assert inv_ref["overall"] == "INVALID"
    assert inv_cand["overall"] == "INVALID"

    assert by_id_a["d0000"]["classification"] == "BOTH_PASS"
    assert by_id_a["d0460"]["classification"] == "BOTH_PASS"
    assert by_id_a["d0470"]["classification"] == "CLEARANCE_REGRESSION"
    assert by_id_a["d0500"]["classification"] == "CLEARANCE_REGRESSION"
    assert by_id_a["d0700"]["classification"] == "BOTH_FAIL"

    # Repair exists ONLY for d0500 (never fabricated for other cases!)
    assert index_a["repair"]["case_id"] == "d0500"
    assert not (rdir_a / "plots" / "d0470_repair.json").exists()
    assert (rdir_a / "plots" / "d0500_repair.json").is_file()

    assert index_a["minimum"]["status"] == "UNRESOLVED"
    assert index_a["minimum"]["unresolved_duration_us"] == [300_000]

    # 2. Fixture B: CONFIRMED minimum at 470 ms with 66-case strip verifying < 300 KiB initial budget
    scan_b = tmp_path / "scan_confirmed"
    scan_b.mkdir()
    pairs_66: list[dict[str, Any]] = []
    # 0..500 step 10 (51 points) + 520..800 step 20 (15 points) = 66 pairs
    durations_ms = list(range(0, 501, 10)) + list(range(520, 801, 20))
    assert len(durations_ms) == 66
    for d_ms in durations_ms:
        cid = f"d{d_ms:04d}"
        dur_us = d_ms * 1000
        stage = "coarse" if d_ms % 20 == 0 else "minimum_grid"
        if d_ms < 470:
            cls = "BOTH_PASS"
            r_dir, c_dir = b_0460_r, b_0460_c
            r_ov, c_ov, r_clr, c_clr = "PASS", "PASS", 0.12, 0.015
        elif d_ms < 600:
            cls = "CLEARANCE_REGRESSION"
            r_dir, c_dir = b_0500_r, b_0500_c
            r_ov, c_ov, r_clr, c_clr = "PASS", "FAIL", 0.1165, -0.0932
        else:
            cls = "BOTH_FAIL"
            r_dir, c_dir = b_0700_r, b_0700_c
            r_ov, c_ov, r_clr, c_clr = "FAIL", "FAIL", -0.04, -0.22
        pairs_66.append(
            {
                "case_id": cid,
                "duration_us": dur_us,
                "stage": stage,
                "classification": cls,
                "reference_run_dir": str(r_dir),
                "candidate_run_dir": str(c_dir),
                "reference_overall": r_ov,
                "candidate_overall": c_ov,
                "reference_clearance_m": r_clr,
                "candidate_clearance_m": c_clr,
            }
        )

    scan_summary_b = {
        "schema": "margin.recovery.scan.v2",
        "evidence_mode": "modeled_timing",
        "onset_us": ONSET_US,
        "pairs": pairs_66,
        "minimum": {
            "status": "CONFIRMED",
            "duration_us": 470_000,
            "onset_us": ONSET_US,
            "range_us": [0, 500_000],
            "step_us": 10_000,
            "unresolved_duration_us": [],
            "label": "Smallest tested duration on the 10 ms grid at onset 3.70 s, within 0..500 ms: 470 ms (CONFIRMED)",
        },
        "repair": None,
        "refinements": [],
        "source": copy.deepcopy(ref_sum_base["source"]),
        "environment": copy.deepcopy(ref_sum_base["environment"]),
        "execution_counts": {"sweep_branches": 132, "repair_branches": 0, "refinement_branches": 0, "total_branches": 132},
    }
    (scan_b / "scan_summary.json").write_text(
        json.dumps(scan_summary_b, indent=2) + "\n", encoding="utf-8"
    )

    res_b = export_report(scan_b)
    rdir_b = Path(res_b["report_dir"])
    index_b = load_strict_json(rdir_b / "index.json")
    meta_b = load_strict_json(rdir_b / "meta.json")
    REPORT_VALIDATOR.validate(index_b)

    assert len(index_b["cases"]) == 66
    assert index_b["minimum"]["status"] == "CONFIRMED"
    assert index_b["minimum"]["duration_us"] == 470_000
    assert index_b["repair"] is None
    assert meta_b["neighbor"]["case_id"] == "d0460"
    assert meta_b["neighbor"]["classification"] == "BOTH_PASS"

    # Even with all 66 cases in index.json + meta.json, initial UI assets MUST be < 300 KiB!
    initial_66_bytes = sum(
        (rdir_b / name).stat().st_size
        for name in ("index.html", "style.css", "app.js", "index.json", "meta.json")
    )
    assert initial_66_bytes < INITIAL_UI_BUDGET_BYTES, (
        f"66-case initial UI assets {initial_66_bytes} bytes >= 300 KiB"
    )


def test_loopback_static_server_serving_path_jail_and_read_only(tmp_path: Path) -> None:
    """Verify loopback server serves valid report files, blocks ../ traversal, and rejects POST/PUT/DELETE."""
    report_dir = tmp_path / "served_report"
    export_report(_get_real_incident_dir(), report_dir=report_dir)

    # Plant a secret sibling file outside report_dir to verify path jail
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET_OUTSIDE_JAIL\n", encoding="utf-8")

    server = create_static_server(report_dir, port=0)
    host, port = server.server_address
    assert host == "127.0.0.1"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def _req(method: str, path: str) -> tuple[int, dict[str, str], bytes]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request(method, path)
                resp = conn.getresponse()
                body = resp.read()
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                return resp.status, hdrs, body
            finally:
                conn.close()

        # Valid GET requests
        status, hdrs, body = _req("GET", "/")
        assert status == 200
        assert "text/html" in hdrs.get("content-type", "")
        assert b"MARGIN: Recovery Window" in body

        status, hdrs, body = _req("GET", "/index.html")
        assert status == 200
        assert "text/html" in hdrs.get("content-type", "")

        status, hdrs, body = _req("GET", "/index.json")
        assert status == 200
        assert "application/json" in hdrs.get("content-type", "")
        parsed_idx = json.loads(body.decode("utf-8"))
        REPORT_VALIDATOR.validate(parsed_idx)

        status, hdrs, body = _req("GET", "/plots/d0500.json")
        assert status == 200
        assert "application/json" in hdrs.get("content-type", "")
        assert json.loads(body.decode("utf-8"))["case_id"] == "d0500"

        status, hdrs, body = _req("GET", "/plots/d0500_repair.json")
        assert status == 200
        assert json.loads(body.decode("utf-8"))["variants"][0]["role"] == "repair"

        # Directory listing must be forbidden
        status, _, _ = _req("GET", "/plots/")
        assert status == 403

        # Path traversal attacks must all be blocked (403) and never leak secret.txt
        for attack in (
            "/../secret.txt",
            "/%2e%2e/secret.txt",
            "/plots/../../secret.txt",
            "/plots/%2e%2e/%2e%2e/secret.txt",
            "/..\\secret.txt",
        ):
            status, _, body = _req("GET", attack)
            assert status == 403, f"expected 403 for traversal {attack!r}, got {status}"
            assert b"TOP_SECRET_OUTSIDE_JAIL" not in body

        # Read-only: zero write/mutation endpoints (405 Method Not Allowed)
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            status, hdrs, _ = _req(method, "/index.json")
            assert status == 405, f"expected 405 for {method}, got {status}"
            assert "GET" in hdrs.get("allow", "")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_cli_report_rejects_traversal_and_exports_cleanly(tmp_path: Path) -> None:
    """Verify cli_report rejects path traversal with EXIT_INCOMPATIBLE and exports valid dir with EXIT_OK."""
    bad_args = Namespace(scan_dir=Path("../out/incident"), serve=False, port=0, no_open=True)
    assert cli_report(bad_args) == EXIT_INCOMPATIBLE

    missing_args = Namespace(scan_dir=tmp_path / "does_not_exist", serve=False, port=0, no_open=True)
    assert cli_report(missing_args) == EXIT_INCOMPATIBLE

    # Copy incident manifest + branches into tmp_path so CLI writes tmp_path/inc/report cleanly
    inc_copy = tmp_path / "inc"
    shutil.copytree(_get_real_incident_dir(), inc_copy, ignore=shutil.ignore_patterns("report", "replay", "db"))
    ok_args = Namespace(scan_dir=inc_copy, serve=False, port=0, no_open=True)
    assert cli_report(ok_args) == EXIT_OK
    assert (inc_copy / "report" / "index.json").is_file()
    REPORT_VALIDATOR.validate(load_strict_json(inc_copy / "report" / "index.json"))
