"""Release regression case generation (`generate_accepted_regression_case`) and `margin verify` contract tests."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import tempfile
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

import margin.run as margin_run
from margin.analysis import (
    REPEATABILITY_POS_TOL_M,
    REPEATABILITY_ROLL_TOL_RAD,
    REPEATABILITY_VEL_TOL_MPS,
    build_invalid_summary,
    load_strict_json,
    validate_and_score_run_dir,
)
from margin.cli import (
    EXIT_INCOMPATIBLE,
    EXIT_INVALID,
    EXIT_OK,
    EXIT_VERIFY_CHANGED,
    main as cli_main,
)
from margin.model import (
    EVIDENCE_MODE,
    MODEL_CONSTANTS,
    ONSET_US,
    POSITION_GUARD_M,
    SPEED_GUARD_MPS,
    TILT_GUARD_RAD,
    CaseValidationError,
)
from margin.run import (
    REGRESSION_SCHEMA_ID,
    VERIFY_RESULT_SCHEMA_ID,
    cli_verify,
    generate_accepted_regression_case,
    validate_regression_case_dict,
)
from margin.runtime import REPO_ROOT

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iter_json_strings(node: Any) -> list[str]:
    out: list[str] = []
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, list):
        for item in node:
            out.extend(_iter_json_strings(item))
    elif isinstance(node, dict):
        for k, v in node.items():
            out.append(str(k))
            out.extend(_iter_json_strings(v))
    return out


def _assert_portable_json(payload: dict[str, Any], raw_text: str) -> None:
    home_str = Path.home().as_posix()
    repo_str = REPO_ROOT.resolve().as_posix()
    forbidden_substrings = (
        home_str,
        repo_str,
        "/Users/",
        "/home/",
        "/var/",
        "/tmp/",
        "/private/",
        "file://",
    )
    for token in forbidden_substrings:
        assert token not in raw_text, f"found machine-specific path substring {token!r} in regression JSON"

    for s in _iter_json_strings(payload):
        assert not s.startswith("/"), f"string starts with absolute '/' prefix: {s!r}"
        assert not s.startswith("\\"), f"string starts with backslash prefix: {s!r}"
        assert not _WIN_DRIVE_RE.match(s), f"string contains Windows drive path: {s!r}"
        for token in forbidden_substrings:
            assert token not in s, f"string contains machine-specific path {token!r}: {s!r}"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


_FALLBACK_INCIDENT_DIR: Path | None = None


def _scan_dir() -> Path:
    """Return a real scan directory if present, else generate a real 500 ms incident once per session."""
    global _FALLBACK_INCIDENT_DIR
    for candidate in (REPO_ROOT / "out" / "scan", REPO_ROOT / "out" / "scan_release"):
        if (candidate / "scan_summary.json").is_file():
            return candidate
    if _FALLBACK_INCIDENT_DIR is None or not (_FALLBACK_INCIDENT_DIR / "incident_manifest.json").is_file():
        tmp_inc = Path(tempfile.mkdtemp(prefix="margin_release_test_inc_")) / "incident"
        rc = margin_run.cli_run(Namespace(duration_ms=500, out=tmp_inc, dt_us=2000))
        assert rc == EXIT_OK
        _FALLBACK_INCIDENT_DIR = tmp_inc
    return _FALLBACK_INCIDENT_DIR


def test_committed_recovery_window_json_is_valid_portable_and_clean() -> None:
    committed = REPO_ROOT / "cases" / "recovery-window.json"
    assert committed.is_file(), f"missing committed release case: {committed}"
    raw_text = committed.read_text(encoding="utf-8")
    loaded = load_strict_json(committed)
    validate_regression_case_dict(loaded)
    _assert_portable_json(loaded, raw_text)
    assert loaded["origin"]["source"]["dirty"] is False
    assert loaded["origin"]["source"]["implementation_commit"] != "uncommitted"
    assert loaded["origin"]["measured"]["minimum_witness_duration_us"] == 470_000


def test_generate_accepted_regression_case_from_scan_is_portable_and_exact(tmp_path: Path) -> None:
    scan_dir = _scan_dir()
    is_scan_layout = (scan_dir / "scan_summary.json").is_file()
    out_case = tmp_path / "recovery-window.json"

    generated = generate_accepted_regression_case(scan_dir, out_path=out_case)
    assert out_case.is_file()

    raw_text = out_case.read_text(encoding="utf-8")
    loaded = load_strict_json(out_case)
    assert loaded == generated
    validate_regression_case_dict(loaded)

    # Portability: zero absolute paths or host home/repo directories anywhere in JSON
    _assert_portable_json(loaded, raw_text)

    # Exact top-level contract
    assert loaded["schema"] == REGRESSION_SCHEMA_ID
    assert loaded["case_id"] == "d0500"
    assert loaded["evidence_mode"] == EVIDENCE_MODE
    assert loaded["experiment"] == {
        "onset_us": ONSET_US,
        "duration_us": 500_000,
        "physics_dt_us": 2000,
        "model": MODEL_CONSTANTS,
    }
    assert loaded["policies"] == {
        "reference": "latest",
        "candidate": "fifo",
        "repair": "latest",
    }
    assert loaded["thresholds_and_guards"] == {
        "clearance_guard_m": POSITION_GUARD_M,
        "altitude_guard_m": POSITION_GUARD_M,
        "tilt_guard_rad": TILT_GUARD_RAD,
        "recovery_position_guard_m": POSITION_GUARD_M,
        "recovery_speed_guard_mps": SPEED_GUARD_MPS,
        "repeatability_pos_tol_m": REPEATABILITY_POS_TOL_M,
        "repeatability_vel_tol_mps": REPEATABILITY_VEL_TOL_MPS,
        "repeatability_roll_tol_rad": REPEATABILITY_ROLL_TOL_RAD,
    }
    assert loaded["expected"] == {
        "reference": "PASS",
        "candidate_clearance": "FAIL",
        "repair": "PASS",
        "pair_classification": "CLEARANCE_REGRESSION",
    }
    assert loaded["reproduction"] == {
        "setup": "uv sync --locked",
        "verify": "uv run margin verify cases/recovery-window.json --out out/verify",
        "replay": "uv run margin replay out/scan --duration-ms 500",
        "report": "uv run margin report out/scan --serve",
    }

    # Origin hashes match actual headline 500 ms trio artifacts on disk
    if is_scan_layout:
        ref_summary_path = scan_dir / "runs" / "d0500-reference-h2000-a00" / "margin" / "summary.json"
        cand_summary_path = scan_dir / "runs" / "d0500-candidate-h2000-a00" / "margin" / "summary.json"
        rep_summary_path = scan_dir / "repair" / "margin" / "summary.json"
    else:
        ref_summary_path = scan_dir / "reference" / "margin" / "summary.json"
        cand_summary_path = scan_dir / "candidate" / "margin" / "summary.json"
        rep_summary_path = scan_dir / "repair" / "margin" / "summary.json"

    origin = loaded["origin"]
    assert origin["summary_hashes"] == {
        "reference": _sha256(ref_summary_path),
        "candidate": _sha256(cand_summary_path),
        "repair": _sha256(rep_summary_path),
    }
    ref_sum = load_strict_json(ref_summary_path)
    cand_sum = load_strict_json(cand_summary_path)
    rep_sum = load_strict_json(rep_summary_path)
    assert origin["artifact_hashes"] == {
        "reference": ref_sum["files"],
        "candidate": cand_sum["files"],
        "repair": rep_sum["files"],
    }
    assert origin["source"] == ref_sum["source"]
    assert origin["environment"] == ref_sum["environment"]

    measured = origin["measured"]
    assert measured["reference_clearance_m"] == pytest.approx(0.1165458, abs=1e-4)
    assert measured["candidate_clearance_m"] == pytest.approx(-0.0932265, abs=1e-4)
    assert measured["repair_clearance_m"] == pytest.approx(0.1165458, abs=1e-4)
    assert measured["max_guidance_age_us"] == 520_000
    assert measured["first_clearance_crossing_us"] == 4_982_000
    assert measured["clearance_min_t_us"] == 5_214_000
    assert measured["repeatability_max_pos_diff_m"] <= REPEATABILITY_POS_TOL_M
    if is_scan_layout:
        assert measured["minimum_witness_duration_us"] == 470_000
    else:
        assert measured["minimum_witness_duration_us"] is None


def test_margin_verify_exit_0_non_mutation_and_overwrite_refusal(tmp_path: Path) -> None:
    case_file = tmp_path / "recovery-window.json"
    generate_accepted_regression_case(_scan_dir(), out_path=case_file)

    before_bytes = case_file.read_bytes()
    before_mtime_ns = case_file.stat().st_mtime_ns

    out_dir = tmp_path / "verify_ok"
    rc = cli_main(["verify", str(case_file), "--out", str(out_dir)])
    assert rc == EXIT_OK

    # Case file must never be mutated
    assert case_file.read_bytes() == before_bytes
    assert case_file.stat().st_mtime_ns == before_mtime_ns

    result_path = out_dir / "verify_result.json"
    assert result_path.is_file()
    result = load_strict_json(result_path)
    assert result["schema"] == VERIFY_RESULT_SCHEMA_ID
    assert result["status"] == "MATCHED"
    assert result["exit_code"] == 0
    assert result["case_id"] == "d0500"
    assert result["evidence_mode"] == EVIDENCE_MODE
    assert result["case_file_sha256"] == _sha256(case_file)
    assert result["reason"] is None

    assert result["actual"] == {
        "reference": "PASS",
        "candidate_overall": "FAIL",
        "candidate_clearance": "FAIL",
        "repair": "PASS",
        "pair_classification": "CLEARANCE_REGRESSION",
    }
    assert all(result["checks"].values())
    assert result["repeatability"]["ok"] is True
    assert result["repeatability"]["passed"] is True
    assert result["repeatability"]["max_pos_diff_m"] <= REPEATABILITY_POS_TOL_M
    assert result["repeatability"]["max_vel_diff_mps"] <= REPEATABILITY_VEL_TOL_MPS
    assert result["repeatability"]["max_roll_diff_rad"] <= REPEATABILITY_ROLL_TOL_RAD

    # Authoritatively re-validate all three executed branches and verify shared group identity
    reval = {
        role: validate_and_score_run_dir(out_dir / role, check_hashes=True)
        for role in ("reference", "candidate", "repair")
    }
    for role, summ in reval.items():
        assert summ["complete"] is True and summ["valid"] is True
        assert result["branches"][role]["run_id"] == summ["run_id"]
        assert result["branches"][role]["summary_sha256"] == _sha256(
            out_dir / role / "margin" / "summary.json"
        )
    assert reval["reference"]["run_id"] != reval["repair"]["run_id"]
    assert reval["reference"]["source"] == reval["candidate"]["source"] == reval["repair"]["source"]
    assert (
        reval["reference"]["environment"]
        == reval["candidate"]["environment"]
        == reval["repair"]["environment"]
    )

    # Overwrite refusal on already-completed --out (exit 3)
    orig_result_bytes = result_path.read_bytes()
    assert cli_main(["verify", str(case_file), "--out", str(out_dir)]) == EXIT_INCOMPATIBLE
    assert result_path.read_bytes() == orig_result_bytes
    assert case_file.read_bytes() == before_bytes

    # Overwrite refusal when only a branch directory already exists (without verify_result.json)
    partial_out = tmp_path / "verify_partial"
    shutil.copytree(out_dir / "reference" / "margin", partial_out / "reference" / "margin")
    assert cli_main(["verify", str(case_file), "--out", str(partial_out)]) == EXIT_INCOMPATIBLE
    assert not (partial_out / "verify_result.json").exists()


def test_margin_verify_future_commit_compat_with_older_dummy_sha(tmp_path: Path) -> None:
    payload = generate_accepted_regression_case(_scan_dir())
    payload["origin"]["source"]["implementation_commit"] = "0" * 40
    payload["origin"]["source"]["dirty"] = False

    case_file = tmp_path / "older-origin.json"
    _write_json(case_file, payload)
    before_bytes = case_file.read_bytes()
    before_mtime_ns = case_file.stat().st_mtime_ns

    out_dir = tmp_path / "verify_future_commit"
    rc = cli_main(["verify", str(case_file), "--out", str(out_dir)])
    assert rc == EXIT_OK

    assert case_file.read_bytes() == before_bytes
    assert case_file.stat().st_mtime_ns == before_mtime_ns

    result = load_strict_json(out_dir / "verify_result.json")
    assert result["status"] == "MATCHED"
    assert result["exit_code"] == 0
    assert result["origin_source"]["implementation_commit"] == "0" * 40
    assert result["origin_commit_matches_current"] is False
    assert result["checks"]["group_identity_consistent"] is True


def test_margin_verify_exit_1_on_changed_expected_outcome_never_mutates_case(tmp_path: Path) -> None:
    payload = generate_accepted_regression_case(_scan_dir())
    payload["expected"]["candidate_clearance"] = "PASS"

    case_file = tmp_path / "changed-expected.json"
    _write_json(case_file, payload)
    before_bytes = case_file.read_bytes()
    before_mtime_ns = case_file.stat().st_mtime_ns

    out_dir = tmp_path / "verify_changed"
    rc = cli_main(["verify", str(case_file), "--out", str(out_dir)])
    assert rc == EXIT_VERIFY_CHANGED

    assert case_file.read_bytes() == before_bytes
    assert case_file.stat().st_mtime_ns == before_mtime_ns

    result = load_strict_json(out_dir / "verify_result.json")
    assert result["status"] == "CHANGED"
    assert result["exit_code"] == 1
    assert result["checks"]["all_branches_valid"] is True
    assert result["checks"]["repeatability_ok"] is True
    assert result["checks"]["candidate_clearance_matched"] is False
    assert result["expected"]["candidate_clearance"] == "PASS"
    assert result["actual"]["candidate_clearance"] == "FAIL"
    assert result["reason"] and "candidate clearance" in result["reason"]


def test_margin_verify_exit_2_on_invalid_execution_never_mutates_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan_dir = _scan_dir()
    case_file = tmp_path / "recovery-window.json"
    generate_accepted_regression_case(scan_dir, out_path=case_file)
    before_bytes = case_file.read_bytes()
    before_mtime_ns = case_file.stat().st_mtime_ns

    # Map roles to existing real validated headline dirs for fast non-failing branches
    valid_sources = {
        "reference": scan_dir / "runs" / "d0500-reference-h2000-a00",
        "candidate": scan_dir / "runs" / "d0500-candidate-h2000-a00",
        "repair": scan_dir / "repair",
    }

    def fake_evaluate_invalid_candidate(case: dict[str, Any], run_root: Path) -> dict[str, Any]:
        role = case["role"]
        if role == "candidate":
            return build_invalid_summary(
                run_id=case["run_id"],
                case_id=case["case_id"],
                role=role,
                error="injected invalid candidate branch",
            )
        shutil.copytree(valid_sources[role] / "margin", run_root / "margin")
        return load_strict_json(run_root / "margin" / "summary.json")

    monkeypatch.setattr(margin_run, "evaluate_case", fake_evaluate_invalid_candidate)

    out_dir = tmp_path / "verify_invalid_branch"
    rc = cli_main(["verify", str(case_file), "--out", str(out_dir)])
    assert rc == EXIT_INVALID

    assert case_file.read_bytes() == before_bytes
    assert case_file.stat().st_mtime_ns == before_mtime_ns

    result = load_strict_json(out_dir / "verify_result.json")
    assert result["status"] == "INVALID"
    assert result["exit_code"] == 2
    assert result["checks"]["all_branches_valid"] is False
    assert result["branches"]["candidate"]["valid"] is False
    assert result["branches"]["candidate"]["overall"] == "INVALID"
    assert result["reason"] and "candidate invalid" in result["reason"]

    # Also test exit 2 when repeatability fails across otherwise valid branches
    def fake_evaluate_copy_valid(case: dict[str, Any], run_root: Path) -> dict[str, Any]:
        role = case["role"]
        shutil.copytree(valid_sources[role] / "margin", run_root / "margin")
        return load_strict_json(run_root / "margin" / "summary.json")

    monkeypatch.setattr(margin_run, "evaluate_case", fake_evaluate_copy_valid)
    monkeypatch.setattr(
        margin_run,
        "check_repeatability",
        lambda ref_root, rep_root: {
            "passed": False,
            "compatible": True,
            "valid": True,
            "distinct_run_id": True,
            "max_pos_diff_m": 1e-4,
            "max_vel_diff_mps": 0.0,
            "max_roll_diff_rad": 0.0,
            "tolerance_pos_m": REPEATABILITY_POS_TOL_M,
            "tolerance_vel_mps": REPEATABILITY_VEL_TOL_MPS,
            "tolerance_roll_rad": REPEATABILITY_ROLL_TOL_RAD,
            "reason": "injected repeatability exceedance",
        },
    )

    out_dir_rep = tmp_path / "verify_bad_repeat"
    rc_rep = cli_main(["verify", str(case_file), "--out", str(out_dir_rep)])
    assert rc_rep == EXIT_INVALID
    assert case_file.read_bytes() == before_bytes

    result_rep = load_strict_json(out_dir_rep / "verify_result.json")
    assert result_rep["status"] == "INVALID"
    assert result_rep["exit_code"] == 2
    assert result_rep["checks"]["repeatability_ok"] is False
    assert result_rep["repeatability"]["ok"] is False
    assert result_rep["reason"] and "repeatability failed" in result_rep["reason"]


def test_margin_verify_exit_3_on_incompatibilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = generate_accepted_regression_case(_scan_dir())
    valid_case = tmp_path / "valid.json"
    _write_json(valid_case, base)

    # (a) Altered experiment.model.mass_kg -> exit 3
    bad_model = copy.deepcopy(base)
    bad_model["experiment"]["model"]["mass_kg"] = 1.25
    bad_model_path = tmp_path / "bad_model.json"
    _write_json(bad_model_path, bad_model)
    assert cli_main(["verify", str(bad_model_path), "--out", str(tmp_path / "out_a")]) == EXIT_INCOMPATIBLE
    assert not (tmp_path / "out_a").exists()
    with pytest.raises(CaseValidationError):
        validate_regression_case_dict(bad_model)

    # (b) Unsupported duration_us = 505000 -> exit 3
    bad_dur = copy.deepcopy(base)
    bad_dur["experiment"]["duration_us"] = 505_000
    bad_dur["case_id"] = "d0505"
    bad_dur_path = tmp_path / "bad_dur.json"
    _write_json(bad_dur_path, bad_dur)
    assert cli_main(["verify", str(bad_dur_path), "--out", str(tmp_path / "out_b")]) == EXIT_INCOMPATIBLE
    assert not (tmp_path / "out_b").exists()

    # (c) Path traversal ../escape in --out and in case_file -> exit 3
    assert cli_main(["verify", str(valid_case), "--out", "../escape"]) == EXIT_INCOMPATIBLE
    assert cli_main(["verify", "../escape.json", "--out", str(tmp_path / "out_c")]) == EXIT_INCOMPATIBLE

    # (d) Overwrite refusal: existing regular file at --out, or existing verify_result.json -> exit 3
    reg_file_out = tmp_path / "existing_file"
    reg_file_out.write_text("do not overwrite\n", encoding="utf-8")
    assert cli_main(["verify", str(valid_case), "--out", str(reg_file_out)]) == EXIT_INCOMPATIBLE
    assert reg_file_out.read_text(encoding="utf-8") == "do not overwrite\n"

    completed_out = tmp_path / "already_done"
    completed_out.mkdir()
    (completed_out / "verify_result.json").write_text("{}\n", encoding="utf-8")
    assert cli_main(["verify", str(valid_case), "--out", str(completed_out)]) == EXIT_INCOMPATIBLE

    # (e) Unexpected ELODIN_BACKEND=jax-cpu -> exit 3 (both via cli_main and direct cli_verify)
    monkeypatch.setenv("ELODIN_BACKEND", "jax-cpu")
    assert cli_main(["verify", str(valid_case), "--out", str(tmp_path / "out_e1")]) == EXIT_INCOMPATIBLE
    assert (
        cli_verify(Namespace(case_file=valid_case, out=tmp_path / "out_e2")) == EXIT_INCOMPATIBLE
    )
    monkeypatch.delenv("ELODIN_BACKEND")

    # (f) Additional strict contract rejections -> exit 3
    # Non-finite JSON (NaN)
    nan_path = tmp_path / "nan_case.json"
    nan_text = valid_case.read_text(encoding="utf-8").replace(
        '"repeatability_max_pos_diff_m": 0.0', '"repeatability_max_pos_diff_m": NaN'
    )
    nan_path.write_text(nan_text, encoding="utf-8")
    assert cli_main(["verify", str(nan_path), "--out", str(tmp_path / "out_f1")]) == EXIT_INCOMPATIBLE

    # Non-modeled evidence_mode
    bad_mode = copy.deepcopy(base)
    bad_mode["evidence_mode"] = "planning_calculation"
    bad_mode_path = tmp_path / "bad_mode.json"
    _write_json(bad_mode_path, bad_mode)
    assert cli_main(["verify", str(bad_mode_path), "--out", str(tmp_path / "out_f2")]) == EXIT_INCOMPATIBLE

    # Missing case_file
    assert (
        cli_main(["verify", str(tmp_path / "does_not_exist.json"), "--out", str(tmp_path / "out_f3")])
        == EXIT_INCOMPATIBLE
    )

    # Altered thresholds_and_guards
    bad_guard = copy.deepcopy(base)
    bad_guard["thresholds_and_guards"]["clearance_guard_m"] = 0.01
    bad_guard_path = tmp_path / "bad_guard.json"
    _write_json(bad_guard_path, bad_guard)
    assert cli_main(["verify", str(bad_guard_path), "--out", str(tmp_path / "out_f4")]) == EXIT_INCOMPATIBLE

    # Invalid expected verdict enum
    bad_exp = copy.deepcopy(base)
    bad_exp["expected"]["candidate_clearance"] = "INVALID"
    bad_exp_path = tmp_path / "bad_exp.json"
    _write_json(bad_exp_path, bad_exp)
    assert cli_main(["verify", str(bad_exp_path), "--out", str(tmp_path / "out_f5")]) == EXIT_INCOMPATIBLE

    # Invalid policies mapping
    bad_pol = copy.deepcopy(base)
    bad_pol["policies"]["candidate"] = "latest"
    bad_pol_path = tmp_path / "bad_pol.json"
    _write_json(bad_pol_path, bad_pol)
    assert cli_main(["verify", str(bad_pol_path), "--out", str(tmp_path / "out_f6")]) == EXIT_INCOMPATIBLE
