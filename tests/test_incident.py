"""Gates G05 & G07: 500 ms headline incident, repair repeatability, lineage, schemas, CLI guards."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import jsonschema
import pytest

import margin.run as margin_run
from margin.cli import EXIT_INCOMPATIBLE, EXIT_OK, main as cli_main
from margin.model import make_case_dict
from margin.run import TRACE_COLUMNS, OverwriteRefusedError, evaluate_case
from margin.runtime import REPO_ROOT


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_trace(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == TRACE_COLUMNS
        return list(reader)


def _load_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_500ms_headline_incident_repair_lineage_and_schemas(tmp_path: Path) -> None:
    out_dir = tmp_path / "incident"
    rc = cli_main(["run", "--duration-ms", "500", "--out", str(out_dir)])
    assert rc == EXIT_OK

    manifest_path = out_dir / "incident_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["all_valid"] is True
    assert set(manifest["branches"].keys()) == {"reference", "candidate", "repair"}

    case_schema = json.loads(
        (REPO_ROOT / "contracts" / "case.schema.json").read_text(encoding="utf-8")
    )
    summary_schema = json.loads(
        (REPO_ROOT / "contracts" / "summary.schema.json").read_text(encoding="utf-8")
    )

    summaries: dict[str, dict] = {}
    traces: dict[str, list[dict[str, str]]] = {}
    events_by_role: dict[str, list[dict]] = {}

    for role in ("reference", "candidate", "repair"):
        mdir = out_dir / role / "margin"
        case_obj = json.loads((mdir / "case.json").read_text(encoding="utf-8"))
        summary_obj = json.loads((mdir / "summary.json").read_text(encoding="utf-8"))
        jsonschema.validate(case_obj, case_schema)
        jsonschema.validate(summary_obj, summary_schema)

        assert summary_obj["complete"] is True
        assert summary_obj["valid"] is True
        assert summary_obj["files"]["case_sha256"] == _sha256(mdir / "case.json")
        assert summary_obj["files"]["trace_sha256"] == _sha256(mdir / "trace.csv")
        assert summary_obj["files"]["events_sha256"] == _sha256(mdir / "events.jsonl")

        summaries[role] = summary_obj
        traces[role] = _load_trace(mdir / "trace.csv")
        events_by_role[role] = _load_events(mdir / "events.jsonl")
        assert len(traces[role]) == 6001

    ref_s = summaries["reference"]
    cand_s = summaries["candidate"]
    rep_s = summaries["repair"]

    # Reference PASS (~+116.5 mm)
    assert ref_s["overall"] == "PASS" and ref_s["pass"] is True
    assert ref_s["metrics"]["clearance_m"] == pytest.approx(0.1165458, abs=1e-4)
    assert ref_s["metrics"]["first_clearance_crossing_us"] is None
    assert ref_s["metrics"]["max_guidance_age_us"] == 520_000

    # Candidate valid physical FAIL (~-93.2 mm), clearance FAIL while other 4 monitors PASS
    assert cand_s["overall"] == "FAIL" and cand_s["pass"] is False
    assert cand_s["requirements"]["clearance"]["verdict"] == "FAIL"
    for other_req in ("altitude", "tilt", "recovery_position", "recovery_speed"):
        assert cand_s["requirements"][other_req]["verdict"] == "PASS"
    assert cand_s["metrics"]["clearance_m"] == pytest.approx(-0.0932265, abs=1e-4)
    assert cand_s["metrics"]["first_clearance_crossing_us"] == 4_982_000
    assert cand_s["metrics"]["clearance_min_t_us"] == 5_214_000
    assert cand_s["metrics"]["max_guidance_age_us"] == 520_000

    # Cross-check against independent planning reference (< 0.1 mm)
    ref_calc_path = REPO_ROOT / "reference_calc" / "planar_clean_case.json"
    if ref_calc_path.is_file():
        ref_data = json.loads(ref_calc_path.read_text(encoding="utf-8"))
        ref_latest = next(
            r for r in ref_data["results"] if r["policy"] == "latest" and r["dt_us"] == 2000
        )
        ref_fifo = next(
            r for r in ref_data["results"] if r["policy"] == "fifo" and r["dt_us"] == 2000
        )
        assert abs(ref_s["metrics"]["clearance_m"] - ref_latest["clearance"]) < 1e-4
        assert abs(cand_s["metrics"]["clearance_m"] - ref_fifo["clearance"]) < 1e-4

    # Distinct repair rerun restores PASS and agrees with reference <= 1e-8 across ALL rows
    assert rep_s["overall"] == "PASS" and rep_s["pass"] is True
    assert rep_s["run_id"] != ref_s["run_id"]
    assert rep_s["files"]["case_sha256"] != ref_s["files"]["case_sha256"]
    for r_ref, r_rep in zip(traces["reference"], traces["repair"]):
        assert int(r_ref["t_us"]) == int(r_rep["t_us"])
        for col in ("x_m", "y_m", "z_m"):
            assert abs(float(r_ref[col]) - float(r_rep[col])) <= 1e-8
        for col in ("vx_mps", "vy_mps", "vz_mps"):
            assert abs(float(r_ref[col]) - float(r_rep[col])) <= 1e-8
        assert abs(float(r_ref["roll_rad"]) - float(r_rep["roll_rad"])) <= 1e-8

    # Gate G05 Check 1: Ending-interval applied lineage at 10 ms / 12 ms / 14 ms
    for role in ("reference", "candidate"):
        by_t = {int(r["t_us"]): r for r in traces[role]}
        assert int(by_t[0]["applied_command_id"]) == -1
        assert int(by_t[0]["applied_observation_id"]) == -1
        # Command 2 issued at 8 ms uses bootstrap -1; guidance 1 at 10 ms MUST NOT overwrite it!
        assert int(by_t[10_000]["applied_command_id"]) == 2
        assert int(by_t[10_000]["applied_observation_id"]) == -1
        assert int(by_t[12_000]["applied_command_id"]) == 2
        assert int(by_t[12_000]["applied_observation_id"]) == -1
        # Command 3 issued at 12 ms first takes effect on [12, 14) -> row at 14 ms
        assert int(by_t[14_000]["applied_command_id"]) == 3
        assert int(by_t[14_000]["applied_observation_id"]) == 0

        # Same ending-interval lineage check immediately after recovery (4.210 s guidance)
        # Guidance 421 at 4.210 s switches obs to 210 (ref) / 185 (cand), but command 1052 (4.208 s)
        # still drives [4.210, 4.212) with obs 184! Command 1053 (4.212 s) first drives row 4.214 s.
        assert int(by_t[4_210_000]["applied_command_id"]) == 1052
        assert int(by_t[4_210_000]["applied_observation_id"]) == 184
        assert int(by_t[4_212_000]["applied_command_id"]) == 1052
        assert int(by_t[4_212_000]["applied_observation_id"]) == 184
        assert int(by_t[4_214_000]["applied_command_id"]) == 1053
        expected_post_obs = 210 if role == "reference" else 185
        assert int(by_t[4_214_000]["applied_observation_id"]) == expected_post_obs

    # Gate G05 Check 2: Branch-local observations (every capture equals own branch native state)
    cap_by_role: dict[str, dict[int, dict]] = {}
    for role in ("reference", "candidate"):
        by_t = {int(r["t_us"]): r for r in traces[role]}
        caps = {e["observation_id"]: e for e in events_by_role[role] if e["kind"] == "capture"}
        cap_by_role[role] = caps
        assert len(caps) == 600
        for obs_id, ev in caps.items():
            row = by_t[ev["t_us"]]
            assert ev["position_m"][0] == pytest.approx(float(row["y_m"]), abs=1e-12)
            assert ev["position_m"][1] == pytest.approx(float(row["z_m"]), abs=1e-12)
            assert ev["velocity_mps"][0] == pytest.approx(float(row["vy_mps"]), abs=1e-12)
            assert ev["velocity_mps"][1] == pytest.approx(float(row["vz_mps"]), abs=1e-12)

    # After 4.20 s divergence, candidate and reference capture distinct own-branch states
    assert cap_by_role["reference"][250]["position_m"][0] != pytest.approx(
        cap_by_role["candidate"][250]["position_m"][0], abs=1e-3
    )

    # Overwrite refusal: re-running into the same completed directory returns exit code 3
    orig_ref_summary_bytes = (out_dir / "reference" / "margin" / "summary.json").read_bytes()
    assert cli_main(["run", "--duration-ms", "500", "--out", str(out_dir)]) == EXIT_INCOMPATIBLE
    assert (out_dir / "reference" / "margin" / "summary.json").read_bytes() == orig_ref_summary_bytes

    with pytest.raises(OverwriteRefusedError):
        evaluate_case(
            make_case_dict(role="reference", duration_us=500_000),
            out_dir / "reference",
        )


def test_500ms_1ms_dt_preserves_classifications_and_tight_agreement(tmp_path: Path) -> None:
    ref_case = make_case_dict(role="reference", duration_us=500_000, physics_dt_us=1000)
    cand_case = make_case_dict(role="candidate", duration_us=500_000, physics_dt_us=1000)

    ref_1ms = evaluate_case(ref_case, tmp_path / "ref_1ms")
    cand_1ms = evaluate_case(cand_case, tmp_path / "cand_1ms")

    assert ref_1ms["complete"] is True and ref_1ms["valid"] is True and ref_1ms["overall"] == "PASS"
    assert cand_1ms["complete"] is True and cand_1ms["valid"] is True and cand_1ms["overall"] == "FAIL"
    assert ref_1ms["counts"]["state_rows"] == 12001
    assert cand_1ms["counts"]["state_rows"] == 12001
    assert ref_1ms["metrics"]["clearance_m"] == pytest.approx(0.1165446, abs=1e-4)
    assert cand_1ms["metrics"]["clearance_m"] == pytest.approx(-0.0932262, abs=1e-4)


def test_cli_run_rejects_incompatible_args_and_path_traversal(tmp_path: Path) -> None:
    assert cli_main(["run", "--duration-ms", "505", "--out", str(tmp_path / "bad1")]) == EXIT_INCOMPATIBLE
    assert cli_main(["run", "--duration-ms", "810", "--out", str(tmp_path / "bad2")]) == EXIT_INCOMPATIBLE
    assert cli_main(["run", "--duration-ms", "-10", "--out", str(tmp_path / "bad3")]) == EXIT_INCOMPATIBLE
    assert cli_main(["run", "--duration-ms", "500", "--dt-us", "500", "--out", str(tmp_path / "bad4")]) == EXIT_INCOMPATIBLE
    assert cli_main(["run", "--duration-ms", "500", "--out", "../escape"]) == EXIT_INCOMPATIBLE


def test_callback_fatal_error_writes_schema_valid_invalid_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception inside pre_step cancels stepping and writes complete=False, valid=False, INVALID."""
    calls = {"n": 0}
    real_gust = margin_run.gust_accel_mps2

    def failing_gust(t_s: float) -> float:
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("injected callback fault")
        return real_gust(t_s)

    monkeypatch.setattr(margin_run, "gust_accel_mps2", failing_gust)

    case = make_case_dict(role="nominal", duration_us=0, physics_dt_us=2000)
    run_root = tmp_path / "faulty_run"
    summary = evaluate_case(case, run_root)

    summary_schema = json.loads(
        (REPO_ROOT / "contracts" / "summary.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(summary, summary_schema)

    assert summary["complete"] is False
    assert summary["valid"] is False
    assert summary["pass"] is False
    assert summary["overall"] == "INVALID"
    assert summary["requirements"] is None
    assert summary["metrics"] is None
    assert summary["error"] and "injected callback fault" in summary["error"]
    assert summary["counts"]["state_rows"] < 6001
