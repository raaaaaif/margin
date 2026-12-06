"""Gate G06 & G07: Authoritative evidence validation, corruption rejection, pair classification, lineage invariance, and minimum witness."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from margin.analysis import (
    SUMMARY_SCHEMA_ID,
    TRACE_COLUMNS,
    check_event_lineage_invariance,
    check_repeatability,
    classify_pair,
    compute_minimum_witness,
    load_strict_json,
    sha256_file,
    validate_and_score_run_dir,
)
from margin.cli import EXIT_OK, main as cli_main
from margin.model import make_case_dict
from margin.run import evaluate_case
from margin.runtime import REPO_ROOT


@pytest.fixture(scope="module")
def summary_schema() -> dict[str, Any]:
    return json.loads((REPO_ROOT / "contracts" / "summary.schema.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def report_schema() -> dict[str, Any]:
    return json.loads((REPO_ROOT / "contracts" / "report.schema.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def incident_500_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("evidence_500") / "incident"
    rc = cli_main(["run", "--duration-ms", "500", "--out", str(out_dir)])
    assert rc == EXIT_OK
    return out_dir


def _copy_run_margin(src_run: Path, dst_run: Path) -> Path:
    """Copy only margin/ evidence (never live DB directories)."""
    shutil.copytree(src_run / "margin", dst_run / "margin")
    return dst_run


def _rehash_summary(run_root: Path) -> dict[str, Any]:
    """Recompute and update summary.json file SHA-256 digests so content checks (not hash checks) are exercised."""
    mdir = run_root / "margin"
    summary_path = mdir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["files"] = {
        "case_sha256": sha256_file(mdir / "case.json"),
        "trace_sha256": sha256_file(mdir / "trace.csv"),
        "events_sha256": sha256_file(mdir / "events.jsonl"),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _assert_invalid(summary: dict[str, Any], summary_schema: dict[str, Any], substr: str = "") -> None:
    jsonschema.validate(summary, summary_schema)
    assert summary["complete"] is False
    assert summary["valid"] is False
    assert summary["pass"] is False
    assert summary["overall"] == "INVALID"
    assert summary["requirements"] is None
    assert summary["metrics"] is None
    assert isinstance(summary["error"], str) and len(summary["error"]) > 0
    if substr:
        assert substr.lower() in summary["error"].lower(), f"expected {substr!r} in {summary['error']!r}"


def test_real_500ms_valid_pass_valid_fail_and_repeatability(
    incident_500_dir: Path,
    summary_schema: dict[str, Any],
) -> None:
    ref_s = validate_and_score_run_dir(incident_500_dir / "reference", check_hashes=True)
    cand_s = validate_and_score_run_dir(incident_500_dir / "candidate", check_hashes=True)
    rep_s = validate_and_score_run_dir(incident_500_dir / "repair", check_hashes=True)

    for s in (ref_s, cand_s, rep_s):
        jsonschema.validate(s, summary_schema)
        assert s["complete"] is True
        assert s["valid"] is True

    assert ref_s["overall"] == "PASS" and ref_s["pass"] is True
    assert rep_s["overall"] == "PASS" and rep_s["pass"] is True
    # Finite physical wall crossing MUST remain valid FAIL (never INVALID!)
    assert cand_s["overall"] == "FAIL" and cand_s["pass"] is False
    assert cand_s["requirements"]["clearance"]["verdict"] == "FAIL"
    assert cand_s["metrics"]["clearance_m"] == pytest.approx(-0.0932265, abs=1e-4)

    pair = classify_pair(incident_500_dir / "reference", incident_500_dir / "candidate")
    assert pair["classification"] == "CLEARANCE_REGRESSION"
    assert pair["valid"] is True and pair["compatible"] is True

    repeat = check_repeatability(incident_500_dir / "reference", incident_500_dir / "repair")
    assert repeat["passed"] is True
    assert repeat["distinct_run_id"] is True
    assert repeat["max_pos_diff_m"] <= 1e-8
    assert repeat["max_vel_diff_mps"] <= 1e-8
    assert repeat["max_roll_diff_rad"] <= 1e-8


def test_missing_summary_and_hash_corruption_become_invalid(
    incident_500_dir: Path,
    tmp_path: Path,
    summary_schema: dict[str, Any],
) -> None:
    # 1. Missing summary.json (process killed before summary finalization)
    r_missing = _copy_run_margin(incident_500_dir / "reference", tmp_path / "missing_summary")
    (r_missing / "margin" / "summary.json").unlink()
    _assert_invalid(
        validate_and_score_run_dir(r_missing, check_hashes=True),
        summary_schema,
        "summary.json",
    )

    # 2. 1-byte tamper in trace.csv without updating SHA-256
    r_hash = _copy_run_margin(incident_500_dir / "reference", tmp_path / "bad_hash")
    trace_path = r_hash / "margin" / "trace.csv"
    trace_path.write_text(trace_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    _assert_invalid(
        validate_and_score_run_dir(r_hash, check_hashes=True),
        summary_schema,
        "sha-256",
    )

    # 3. Tampered summary.json flipping FAIL -> PASS while hashes still match files on disk
    r_flip = _copy_run_margin(incident_500_dir / "candidate", tmp_path / "flipped_summary")
    s_path = r_flip / "margin" / "summary.json"
    s_obj = load_strict_json(s_path)
    s_obj["overall"] = "PASS"
    s_obj["pass"] = True
    s_obj["requirements"]["clearance"]["verdict"] = "PASS"
    s_path.write_text(json.dumps(s_obj, indent=2) + "\n", encoding="utf-8")
    _assert_invalid(
        validate_and_score_run_dir(r_flip, check_hashes=True),
        summary_schema,
        "overall",
    )


def test_trace_corruptions_become_invalid_even_when_rehashed(
    incident_500_dir: Path,
    tmp_path: Path,
    summary_schema: dict[str, Any],
) -> None:
    def _edit_trace_row(name: str, mutate_fn: Any) -> Path:
        run_dir = _copy_run_margin(incident_500_dir / "reference", tmp_path / name)
        t_path = run_dir / "margin" / "trace.csv"
        with t_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        mutate_fn(rows)
        with t_path.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
        _rehash_summary(run_dir)
        return run_dir

    # 1. Dropped row
    d_drop = _edit_trace_row("drop_row", lambda rows: rows.pop())
    _assert_invalid(validate_and_score_run_dir(d_drop, check_hashes=True), summary_schema, "rows")

    # 2. Inserted NaN in trace.csv
    def _put_nan(rows: list[list[str]]) -> None:
        rows[11][3] = "NaN"

    d_nan = _edit_trace_row("nan_trace", _put_nan)
    _assert_invalid(validate_and_score_run_dir(d_nan, check_hashes=True), summary_schema, "non-finite")

    # 3. Quaternion norm error > 1e-8
    def _bad_quat(rows: list[list[str]]) -> None:
        rows[11][11] = repr(float(rows[11][11]) + 1e-5)

    d_quat = _edit_trace_row("bad_quat", _bad_quat)
    _assert_invalid(validate_and_score_run_dir(d_quat, check_hashes=True), summary_schema, "quaternion")

    # 4. Off-axis planar symmetry violation > 1e-9
    def _bad_planar(rows: list[list[str]]) -> None:
        rows[11][2] = repr(1e-7)  # x_m = 1e-7 > 1e-9

    d_planar = _edit_trace_row("bad_planar", _bad_planar)
    _assert_invalid(validate_and_score_run_dir(d_planar, check_hashes=True), summary_schema, "planar")

    # 5. clearance_m disagrees with 0.57 - |y_m|
    def _bad_clearance(rows: list[list[str]]) -> None:
        rows[11][22] = repr(float(rows[11][22]) + 1e-6)

    d_clr = _edit_trace_row("bad_clr", _bad_clearance)
    _assert_invalid(validate_and_score_run_dir(d_clr, check_hashes=True), summary_schema, "clearance_m")

    # 6. Unknown source ID in trace.csv
    def _bad_obs_id(rows: list[list[str]]) -> None:
        rows[11][21] = "999"

    d_obs = _edit_trace_row("bad_obs_id", _bad_obs_id)
    _assert_invalid(validate_and_score_run_dir(d_obs, check_hashes=True), summary_schema, "unknown")

    # 7. Ending-interval command_id mismatch
    def _bad_cmd_id(rows: list[list[str]]) -> None:
        rows[11][20] = "99"

    d_cmd = _edit_trace_row("bad_cmd_id", _bad_cmd_id)
    _assert_invalid(validate_and_score_run_dir(d_cmd, check_hashes=True), summary_schema, "command_id")


def test_event_and_json_corruptions_become_invalid(
    incident_500_dir: Path,
    tmp_path: Path,
    summary_schema: dict[str, Any],
) -> None:
    def _edit_events(name: str, mutate_fn: Any) -> Path:
        run_dir = _copy_run_margin(incident_500_dir / "reference", tmp_path / name)
        e_path = run_dir / "margin" / "events.jsonl"
        events = [json.loads(line) for line in e_path.read_text(encoding="utf-8").splitlines()]
        mutate_fn(events)
        e_path.write_text(
            "\n".join(json.dumps(ev, separators=(",", ":")) for ev in events) + "\n",
            encoding="utf-8",
        )
        _rehash_summary(run_dir)
        return run_dir

    # 1. Non-consecutive event_seq
    def _bad_seq(events: list[dict[str, Any]]) -> None:
        events[5]["event_seq"] = 999

    _assert_invalid(
        validate_and_score_run_dir(_edit_events("bad_seq", _bad_seq), check_hashes=True),
        summary_schema,
        "event_seq",
    )

    # 2. Non-monotonic t_us
    def _bad_mono(events: list[dict[str, Any]]) -> None:
        events[10]["t_us"] = 0

    _assert_invalid(
        validate_and_score_run_dir(_edit_events("bad_mono", _bad_mono), check_hashes=True),
        summary_schema,
        "non-monotonic",
    )

    # 3. Capture payload ownership mismatch vs branch trace.csv (> 1e-12)
    def _bad_cap(events: list[dict[str, Any]]) -> None:
        cap = next(ev for ev in events if ev["kind"] == "capture" and ev["observation_id"] == 200)
        cap["position_m"][0] += 1e-9

    _assert_invalid(
        validate_and_score_run_dir(_edit_events("bad_cap_owner", _bad_cap), check_hashes=True),
        summary_schema,
        "capture",
    )

    # 4. Invalid service accounting (ready shifted by +2000 us -> 8000 us != 6000 us)
    def _bad_service(events: list[dict[str, Any]]) -> None:
        idx = next(i for i, ev in enumerate(events) if ev["kind"] == "ready" and ev["observation_id"] == 0)
        ev = events.pop(idx)
        ev["t_us"] += 2000  # 6000 -> 8000 us
        # Re-insert right before first event with t_us >= 8000
        ins = next(i for i, item in enumerate(events) if item["t_us"] >= 8000)
        events.insert(ins, ev)
        for i, item in enumerate(events):
            item["event_seq"] = i

    _assert_invalid(
        validate_and_score_run_dir(_edit_events("bad_service", _bad_service), check_hashes=True),
        summary_schema,
        "service accounting",
    )

    # 5. Replaced observation consumed by guidance
    def _replaced_consumed(events: list[dict[str, Any]]) -> None:
        rep_ev = next(ev for ev in events if ev["kind"] == "replace")
        replaced_id = rep_ev["old_observation_id"]
        g_ev = next(ev for ev in events if ev["kind"] == "guidance" and ev["t_us"] > rep_ev["t_us"])
        g_ev["observation_id"] = replaced_id

    _assert_invalid(
        validate_and_score_run_dir(_edit_events("replaced_consumed", _replaced_consumed), check_hashes=True),
        summary_schema,
        "replaced",
    )

    # 5b. Start during pause interval [3.70, 4.20) s (placed in valid intra-tick slot before guidance)
    def _start_during_pause(events: list[dict[str, Any]]) -> None:
        idx = next(i for i, ev in enumerate(events) if ev["kind"] == "start" and ev["t_us"] == 4_200_000)
        ev = events.pop(idx)
        ev["t_us"] = 4_180_000
        ev["observation_id"] = 209
        ins = next(
            i for i, item in enumerate(events) if item["t_us"] == 4_180_000 and item["kind"] == "guidance"
        )
        events.insert(ins, ev)
        for i, item in enumerate(events):
            item["event_seq"] = i

    _assert_invalid(
        validate_and_score_run_dir(_edit_events("start_during_pause", _start_during_pause), check_hashes=True),
        summary_schema,
        "pause",
    )

    # 5c. Non-increasing ready observation_id
    def _non_increasing_ready(events: list[dict[str, Any]]) -> None:
        ready_ev = next(ev for ev in events if ev["kind"] == "ready" and ev["observation_id"] == 1)
        ready_ev["observation_id"] = 0

    _assert_invalid(
        validate_and_score_run_dir(_edit_events("non_inc_ready", _non_increasing_ready), check_hashes=True),
        summary_schema,
        "active job",
    )

    # 5d. Replaced observation starting
    def _replaced_starts(events: list[dict[str, Any]]) -> None:
        rep_ev = next(ev for ev in events if ev["kind"] == "replace")
        replaced_id = rep_ev["old_observation_id"]
        start_ev = next(ev for ev in events if ev["kind"] == "start" and ev["t_us"] >= 4_200_000)
        start_ev["observation_id"] = replaced_id

    _assert_invalid(
        validate_and_score_run_dir(_edit_events("replaced_starts", _replaced_starts), check_hashes=True),
        summary_schema,
        "replaced",
    )

    # 6. Non-finite JSON (NaN) in summary.json and case.json
    r_nan_json = _copy_run_margin(incident_500_dir / "reference", tmp_path / "nan_json")
    s_path = r_nan_json / "margin" / "summary.json"
    s_path.write_text(
        s_path.read_text(encoding="utf-8").replace("0.002", "NaN", 1),
        encoding="utf-8",
    )
    _assert_invalid(
        validate_and_score_run_dir(r_nan_json, check_hashes=True),
        summary_schema,
        "non-finite",
    )


def test_finite_extreme_wall_crossing_remains_valid_fail(
    incident_500_dir: Path,
    tmp_path: Path,
    summary_schema: dict[str, Any],
) -> None:
    """Confirm a large finite lateral wall crossing (|y| > 0.75 m) scores as valid FAIL, not INVALID."""
    run_dir = _copy_run_margin(incident_500_dir / "candidate", tmp_path / "wall_cross_fail")
    mdir = run_dir / "margin"

    # Shift y_m at one non-capture sample (e.g. step 2607 -> t=5.214 s, not a multiple of 20 ms)
    # beyond the corridor wall |y| = 0.76 m (clearance = -0.19 m), preserving exact clearance_m = 0.57 - |y|.
    with (mdir / "trace.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    idx_5214 = 5_214_000 // 2000 + 1  # +1 for header
    assert int(rows[idx_5214][1]) == 5_214_000
    rows[idx_5214][3] = repr(-0.76)
    rows[idx_5214][22] = repr(0.57 - 0.76)
    with (mdir / "trace.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)

    res = validate_and_score_run_dir(run_dir, check_hashes=False)
    jsonschema.validate(res, summary_schema)
    assert res["complete"] is True
    assert res["valid"] is True
    assert res["overall"] == "FAIL"
    assert res["pass"] is False
    assert res["metrics"]["clearance_m"] == pytest.approx(-0.19, abs=1e-12)
    assert res["requirements"]["clearance"]["verdict"] == "FAIL"


def test_pair_classification_compatibility_and_incomparable(
    incident_500_dir: Path,
    tmp_path: Path,
) -> None:
    # 1. Mismatched source commit -> INCOMPARABLE
    cand_bad_src = _copy_run_margin(incident_500_dir / "candidate", tmp_path / "cand_bad_src")
    s_path = cand_bad_src / "margin" / "summary.json"
    s_obj = load_strict_json(s_path)
    s_obj["source"]["implementation_commit"] = "0" * 40
    s_path.write_text(json.dumps(s_obj, indent=2) + "\n", encoding="utf-8")
    pair = classify_pair(incident_500_dir / "reference", cand_bad_src)
    assert pair["classification"] == "INCOMPARABLE"
    assert pair["compatible"] is False

    # 2. Mismatched environment lock_sha256 -> INCOMPARABLE
    cand_bad_env = _copy_run_margin(incident_500_dir / "candidate", tmp_path / "cand_bad_env")
    s_path2 = cand_bad_env / "margin" / "summary.json"
    s_obj2 = load_strict_json(s_path2)
    s_obj2["environment"]["lock_sha256"] = "f" * 64
    s_path2.write_text(json.dumps(s_obj2, indent=2) + "\n", encoding="utf-8")
    pair2 = classify_pair(incident_500_dir / "reference", cand_bad_env)
    assert pair2["classification"] == "INCOMPARABLE"

    # 3. Invalid candidate branch -> INVALID
    cand_corrupt = _copy_run_margin(incident_500_dir / "candidate", tmp_path / "cand_corrupt")
    (cand_corrupt / "margin" / "summary.json").unlink()
    pair3 = classify_pair(incident_500_dir / "reference", cand_corrupt)
    assert pair3["classification"] == "INVALID"

    # 4. OTHER_REGRESSION: ref PASS, cand clearance PASS, cand altitude FAIL (via consistent rescore)
    # Build a synthetic valid candidate from nominal 0 ms (clearance +114 mm PASS) with z shifted to 0.45 m at a non-capture tick
    nom_dir = tmp_path / "nom0"
    assert cli_main(["run", "--duration-ms", "0", "--out", str(nom_dir)]) == EXIT_OK
    pair_both_pass = classify_pair(nom_dir / "nominal", nom_dir / "candidate")
    assert pair_both_pass["classification"] == "BOTH_PASS"

    cand_alt_fail = _copy_run_margin(nom_dir / "candidate", tmp_path / "cand_alt_fail")
    with (cand_alt_fail / "margin" / "trace.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    # Tick 1 (t=2000 us, not a capture multiple of 20000 us): set z_m=0.45 (altitude margin -0.05 < -0.002 -> FAIL)
    rows[2][4] = repr(0.45)
    with (cand_alt_fail / "margin" / "trace.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    res_alt = validate_and_score_run_dir(
        cand_alt_fail,
        check_hashes=False,
        source=pair_both_pass["reference"]["source"],
        environment=pair_both_pass["reference"]["environment"],
    )
    (cand_alt_fail / "margin" / "summary.json").write_text(
        json.dumps(res_alt, indent=2) + "\n", encoding="utf-8"
    )
    pair_other = classify_pair(nom_dir / "nominal", cand_alt_fail)
    assert pair_other["classification"] == "OTHER_REGRESSION"

    # 5. BOTH_FAIL: both nominal and candidate fail altitude
    ref_alt_fail = _copy_run_margin(nom_dir / "nominal", tmp_path / "ref_alt_fail")
    with (ref_alt_fail / "margin" / "trace.csv").open("r", encoding="utf-8", newline="") as f:
        r_rows = list(csv.reader(f))
    r_rows[2][4] = repr(0.45)
    with (ref_alt_fail / "margin" / "trace.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(r_rows)
    res_ref_alt = validate_and_score_run_dir(
        ref_alt_fail,
        check_hashes=False,
        source=pair_both_pass["reference"]["source"],
        environment=pair_both_pass["reference"]["environment"],
    )
    (ref_alt_fail / "margin" / "summary.json").write_text(
        json.dumps(res_ref_alt, indent=2) + "\n", encoding="utf-8"
    )
    assert classify_pair(ref_alt_fail, cand_alt_fail)["classification"] == "BOTH_FAIL"
    assert classify_pair(ref_alt_fail, nom_dir / "candidate")["classification"] == "REFERENCE_ONLY_FAIL"

    # 6. INCONCLUSIVE: cand clearance sits inside guard [-0.002, +0.002] (e.g. y = 0.569 m -> clearance = +0.001 m)
    cand_inc = _copy_run_margin(nom_dir / "candidate", tmp_path / "cand_inc")
    with (cand_inc / "margin" / "trace.csv").open("r", encoding="utf-8", newline="") as f:
        i_rows = list(csv.reader(f))
    i_rows[2][3] = repr(0.569)
    i_rows[2][22] = repr(0.57 - 0.569)
    with (cand_inc / "margin" / "trace.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(i_rows)
    res_inc = validate_and_score_run_dir(
        cand_inc,
        check_hashes=False,
        source=pair_both_pass["reference"]["source"],
        environment=pair_both_pass["reference"]["environment"],
    )
    (cand_inc / "margin" / "summary.json").write_text(
        json.dumps(res_inc, indent=2) + "\n", encoding="utf-8"
    )
    assert res_inc["overall"] == "INCONCLUSIVE"
    assert classify_pair(nom_dir / "nominal", cand_inc)["classification"] == "INCONCLUSIVE"


def test_event_lineage_invariance_across_2ms_and_1ms(
    incident_500_dir: Path,
    tmp_path: Path,
) -> None:
    """ChatGPT High Trap 02: identical scheduler/control event lineage across dt=2000 us and dt=1000 us."""
    ref_1ms_root = tmp_path / "ref_1ms"
    cand_1ms_root = tmp_path / "cand_1ms"

    s_ref1 = evaluate_case(
        make_case_dict(role="reference", duration_us=500_000, physics_dt_us=1000),
        ref_1ms_root,
    )
    s_cand1 = evaluate_case(
        make_case_dict(role="candidate", duration_us=500_000, physics_dt_us=1000),
        cand_1ms_root,
    )
    assert s_ref1["valid"] is True and s_cand1["valid"] is True

    assert check_event_lineage_invariance(incident_500_dir / "reference", ref_1ms_root) is True
    assert check_event_lineage_invariance(incident_500_dir / "candidate", cand_1ms_root) is True
    # Cross-policy comparison must NOT claim invariance
    assert check_event_lineage_invariance(incident_500_dir / "reference", cand_1ms_root) is False


def test_minimum_witness_semantics_nonmonotonic_both_fail_and_unresolved(
    report_schema: dict[str, Any],
) -> None:
    """Test 10: Exhaustive 0..500 ms grid minimum with no monotonicity assumption."""
    min_schema = report_schema["properties"]["minimum"]

    def _pair(d_ms: int, ref_overall: str, cand_clr: str, cand_overall: str | None = None, *, valid: bool = True, compatible: bool = True) -> dict[str, Any]:
        c_ov = cand_overall or cand_clr
        if not compatible:
            cls = "INCOMPARABLE"
        elif not valid:
            cls = "INVALID"
        elif ref_overall == "PASS" and cand_clr == "FAIL":
            cls = "CLEARANCE_REGRESSION"
        elif ref_overall == "PASS" and cand_clr == "PASS" and c_ov == "FAIL":
            cls = "OTHER_REGRESSION"
        elif ref_overall == "PASS" and c_ov == "PASS":
            cls = "BOTH_PASS"
        elif ref_overall == "FAIL" and c_ov == "FAIL":
            cls = "BOTH_FAIL"
        elif ref_overall == "FAIL" and c_ov == "PASS":
            cls = "REFERENCE_ONLY_FAIL"
        else:
            cls = "INCONCLUSIVE"
        return {
            "duration_us": d_ms * 1000,
            "classification": cls,
            "compatible": compatible,
            "valid": valid and compatible,
            "reference": {"complete": valid, "valid": valid, "overall": ref_overall},
            "candidate": {
                "complete": valid,
                "valid": valid,
                "overall": c_ov,
                "requirements": {"clearance": {"verdict": cand_clr}},
            },
        }

    # 1. Confirmed minimum at 470 ms even with BOTH_FAIL (430) and OTHER_REGRESSION (440) below
    pairs = []
    for d_ms in range(0, 501, 10):
        if d_ms == 430:
            pairs.append(_pair(d_ms, "FAIL", "FAIL", "FAIL"))  # BOTH_FAIL -> conclusively false predicate
        elif d_ms == 440:
            pairs.append(_pair(d_ms, "PASS", "PASS", "FAIL"))  # OTHER_REGRESSION -> conclusively false
        elif d_ms >= 470:
            pairs.append(_pair(d_ms, "PASS", "FAIL", "FAIL"))  # CLEARANCE_REGRESSION
        else:
            pairs.append(_pair(d_ms, "PASS", "PASS", "PASS"))
    res = compute_minimum_witness(pairs)
    jsonschema.validate(res, min_schema)
    assert res["status"] == "CONFIRMED"
    assert res["duration_us"] == 470_000
    assert res["unresolved_duration_us"] == []

    # 2. Non-monotonic grid: 450 ms regresses, 460 ms passes, 470 ms regresses -> picks 450 ms!
    nonmono = [_pair(d_ms, "PASS", "PASS") for d_ms in range(0, 501, 10)]
    nonmono[45] = _pair(450, "PASS", "FAIL")
    nonmono[47] = _pair(470, "PASS", "FAIL")
    res_nm = compute_minimum_witness(nonmono)
    jsonschema.validate(res_nm, min_schema)
    assert res_nm["status"] == "CONFIRMED"
    assert res_nm["duration_us"] == 450_000

    # 3. Missing lower grid point (460 ms dropped) -> UNRESOLVED with smallest confirmed 470 ms
    missing_460 = [p for p in pairs if p["duration_us"] != 460_000]
    res_miss = compute_minimum_witness(missing_460)
    jsonschema.validate(res_miss, min_schema)
    assert res_miss["status"] == "UNRESOLVED"
    assert res_miss["duration_us"] == 470_000
    assert res_miss["unresolved_duration_us"] == [460_000]

    # 4. Inconclusive lower point (460 ms ref PASS, cand clearance INCONCLUSIVE) -> UNRESOLVED
    inc_pairs = list(pairs)
    inc_pairs[46] = _pair(460, "PASS", "INCONCLUSIVE", "INCONCLUSIVE")
    res_inc = compute_minimum_witness(inc_pairs)
    jsonschema.validate(res_inc, min_schema)
    assert res_inc["status"] == "UNRESOLVED"
    assert res_inc["duration_us"] == 470_000
    assert res_inc["unresolved_duration_us"] == [460_000]

    # 5. Invalid lower point (200 ms INVALID) -> UNRESOLVED
    inv_pairs = list(pairs)
    inv_pairs[20] = _pair(200, "PASS", "PASS", valid=False)
    res_inv = compute_minimum_witness(inv_pairs)
    jsonschema.validate(res_inv, min_schema)
    assert res_inv["status"] == "UNRESOLVED"
    assert res_inv["duration_us"] == 470_000
    assert res_inv["unresolved_duration_us"] == [200_000]

    # 6. All PASS -> NONE
    all_pass = [_pair(d_ms, "PASS", "PASS") for d_ms in range(0, 501, 10)]
    res_none = compute_minimum_witness(all_pass)
    jsonschema.validate(res_none, min_schema)
    assert res_none["status"] == "NONE"
    assert res_none["duration_us"] is None
    assert res_none["unresolved_duration_us"] == []
