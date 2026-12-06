"""Gate G11 & Test 10: Exhaustive 0..500 ms minimum-grid witness and neighbor-refinement trigger."""

from __future__ import annotations

import json
from typing import Any

import jsonschema
import pytest

from margin.analysis import (
    compute_minimum_witness,
    should_refine_shorter_neighbor,
)
from margin.runtime import REPO_ROOT


@pytest.fixture(scope="module")
def minimum_schema() -> dict[str, Any]:
    report_schema = json.loads(
        (REPO_ROOT / "contracts" / "report.schema.json").read_text(encoding="utf-8")
    )
    return report_schema["properties"]["minimum"]


def _make_pair(
    duration_ms: int,
    *,
    ref_overall: str = "PASS",
    cand_clearance: str = "PASS",
    cand_overall: str | None = None,
    ref_valid: bool = True,
    cand_valid: bool = True,
    compatible: bool = True,
    ref_clearance_m: float = 0.116,
    cand_clearance_m: float = 0.050,
) -> dict[str, Any]:
    c_ov = cand_overall if cand_overall is not None else cand_clearance
    if not compatible:
        cls = "INCOMPARABLE"
    elif not (ref_valid and cand_valid):
        cls = "INVALID"
    elif ref_overall == "PASS" and cand_clearance == "FAIL":
        cls = "CLEARANCE_REGRESSION"
    elif ref_overall == "PASS" and cand_clearance == "PASS" and c_ov == "FAIL":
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
        "case_id": f"d{duration_ms:04d}",
        "duration_us": duration_ms * 1000,
        "classification": cls,
        "compatible": compatible,
        "valid": bool(ref_valid and cand_valid and compatible),
        "reference": {
            "complete": ref_valid,
            "valid": ref_valid,
            "overall": ref_overall if ref_valid else "INVALID",
            "metrics": {"clearance_m": ref_clearance_m} if ref_valid else None,
        },
        "candidate": {
            "complete": cand_valid,
            "valid": cand_valid,
            "overall": c_ov if cand_valid else "INVALID",
            "requirements": (
                {"clearance": {"verdict": cand_clearance}} if cand_valid else None
            ),
            "metrics": {"clearance_m": cand_clearance_m} if cand_valid else None,
        },
    }


def _full_grid_passing() -> list[dict[str, Any]]:
    return [_make_pair(d_ms) for d_ms in range(0, 501, 10)]


def test_confirmed_minimum_and_exact_wording(minimum_schema: dict[str, Any]) -> None:
    pairs = _full_grid_passing()
    for d_ms in (470, 480, 490, 500):
        pairs[d_ms // 10] = _make_pair(d_ms, ref_overall="PASS", cand_clearance="FAIL")
    # Higher coarse durations (>500 ms) must not interfere with 0..500 ms grid.
    pairs.append(_make_pair(520, ref_overall="PASS", cand_clearance="FAIL"))
    pairs.append(_make_pair(600, ref_overall="FAIL", cand_clearance="FAIL"))

    res = compute_minimum_witness(pairs)
    jsonschema.validate(res, minimum_schema)
    assert res["status"] == "CONFIRMED"
    assert res["duration_us"] == 470_000
    assert res["onset_us"] == 3_700_000
    assert res["range_us"] == [0, 500_000]
    assert res["step_us"] == 10_000
    assert res["unresolved_duration_us"] == []
    assert (
        res["label"]
        == "470 ms (smallest tested duration on the 10 ms grid at onset 3.70 s, within 0..500 ms)"
    )


def test_nonmonotonic_grid_selects_earliest_eligible_without_binary_search(
    minimum_schema: dict[str, Any],
) -> None:
    """Non-monotonic regression islands (e.g., 120 ms regresses, 130..460 ms pass, 470..500 ms regress)."""
    pairs = _full_grid_passing()
    pairs[12] = _make_pair(120, ref_overall="PASS", cand_clearance="FAIL")
    for d_ms in (470, 480, 490, 500):
        pairs[d_ms // 10] = _make_pair(d_ms, ref_overall="PASS", cand_clearance="FAIL")

    res = compute_minimum_witness(pairs)
    jsonschema.validate(res, minimum_schema)
    assert res["status"] == "CONFIRMED"
    assert res["duration_us"] == 120_000
    assert res["unresolved_duration_us"] == []
    assert "120 ms" in res["label"]

    # Also verify d=0 ms eligible is handled cleanly (empty set of shorter durations).
    pairs_zero = _full_grid_passing()
    pairs_zero[0] = _make_pair(0, ref_overall="PASS", cand_clearance="FAIL")
    res_zero = compute_minimum_witness(pairs_zero)
    jsonschema.validate(res_zero, minimum_schema)
    assert res_zero["status"] == "CONFIRMED"
    assert res_zero["duration_us"] == 0
    assert res_zero["unresolved_duration_us"] == []


def test_conclusively_false_lower_points_preserve_confirmed_minimum(
    minimum_schema: dict[str, Any],
) -> None:
    """BOTH_FAIL, OTHER_REGRESSION, REFERENCE_ONLY_FAIL, and half-inconclusive falsifiers all resolve false."""
    pairs = _full_grid_passing()
    # 1. BOTH_FAIL (ref FAIL, cand FAIL) -> ref overall FAIL conclusively falsifies predicate
    pairs[40] = _make_pair(400, ref_overall="FAIL", cand_clearance="FAIL", cand_overall="FAIL")
    # 2. OTHER_REGRESSION (ref PASS, cand clearance PASS, another monitor FAIL -> cand overall FAIL)
    pairs[41] = _make_pair(410, ref_overall="PASS", cand_clearance="PASS", cand_overall="FAIL")
    # 3. REFERENCE_ONLY_FAIL (ref FAIL, cand PASS)
    pairs[42] = _make_pair(420, ref_overall="FAIL", cand_clearance="PASS", cand_overall="PASS")
    # 4. ref INCONCLUSIVE + cand clearance PASS -> cand clearance PASS conclusively falsifies predicate
    pairs[43] = _make_pair(430, ref_overall="INCONCLUSIVE", cand_clearance="PASS", cand_overall="PASS")
    # 5. ref FAIL + cand clearance INCONCLUSIVE -> ref FAIL conclusively falsifies predicate
    pairs[44] = _make_pair(
        440, ref_overall="FAIL", cand_clearance="INCONCLUSIVE", cand_overall="INCONCLUSIVE"
    )
    pairs[47] = _make_pair(470, ref_overall="PASS", cand_clearance="FAIL")

    res = compute_minimum_witness(pairs)
    jsonschema.validate(res, minimum_schema)
    assert res["status"] == "CONFIRMED"
    assert res["duration_us"] == 470_000
    assert res["unresolved_duration_us"] == []


def test_missing_invalid_incomparable_lower_point_marks_unresolved(
    minimum_schema: dict[str, Any],
) -> None:
    # 1. Missing lower duration (460 ms dropped)
    pairs_missing = _full_grid_passing()
    pairs_missing[47] = _make_pair(470, ref_overall="PASS", cand_clearance="FAIL")
    pairs_missing = [p for p in pairs_missing if p["duration_us"] != 460_000]

    res_miss = compute_minimum_witness(pairs_missing)
    jsonschema.validate(res_miss, minimum_schema)
    assert res_miss["status"] == "UNRESOLVED"
    assert res_miss["duration_us"] == 470_000
    assert res_miss["unresolved_duration_us"] == [460_000]
    assert "smallest confirmed witness; minimum unresolved" in res_miss["label"].lower()
    assert "460 ms" in res_miss["label"]
    assert "3.70 s" in res_miss["label"]
    assert "0..500 ms" in res_miss["label"]
    assert "10 ms" in res_miss["label"]

    # 2. Invalid lower branch (0 ms reference invalid)
    pairs_inv = _full_grid_passing()
    pairs_inv[0] = _make_pair(0, ref_valid=False)
    pairs_inv[47] = _make_pair(470, ref_overall="PASS", cand_clearance="FAIL")
    res_inv = compute_minimum_witness(pairs_inv)
    jsonschema.validate(res_inv, minimum_schema)
    assert res_inv["status"] == "UNRESOLVED"
    assert res_inv["duration_us"] == 470_000
    assert res_inv["unresolved_duration_us"] == [0]

    # 3. Incomparable lower pair (250 ms INCOMPARABLE)
    pairs_incmp = _full_grid_passing()
    pairs_incmp[25] = _make_pair(250, compatible=False)
    pairs_incmp[47] = _make_pair(470, ref_overall="PASS", cand_clearance="FAIL")
    res_incmp = compute_minimum_witness(pairs_incmp)
    jsonschema.validate(res_incmp, minimum_schema)
    assert res_incmp["status"] == "UNRESOLVED"
    assert res_incmp["duration_us"] == 470_000
    assert res_incmp["unresolved_duration_us"] == [250_000]


@pytest.mark.parametrize(
    ("ref_ov", "cand_clr"),
    [
        ("PASS", "INCONCLUSIVE"),
        ("INCONCLUSIVE", "FAIL"),
        ("INCONCLUSIVE", "INCONCLUSIVE"),
    ],
)
def test_inconclusive_lower_predicate_marks_unresolved(
    minimum_schema: dict[str, Any],
    ref_ov: str,
    cand_clr: str,
) -> None:
    """When neither conjunct conclusively falsifies the regression predicate, the point is unresolved."""
    pairs = _full_grid_passing()
    pairs[46] = _make_pair(460, ref_overall=ref_ov, cand_clearance=cand_clr, cand_overall=cand_clr)
    pairs[47] = _make_pair(470, ref_overall="PASS", cand_clearance="FAIL")

    res = compute_minimum_witness(pairs)
    jsonschema.validate(res, minimum_schema)
    assert res["status"] == "UNRESOLVED"
    assert res["duration_us"] == 470_000
    assert res["unresolved_duration_us"] == [460_000]
    assert "smallest confirmed witness; minimum unresolved" in res["label"].lower()


def test_unresolved_above_confirmed_minimum_still_confirmed_and_records_gap(
    minimum_schema: dict[str, Any],
) -> None:
    pairs = _full_grid_passing()
    pairs[47] = _make_pair(470, ref_overall="PASS", cand_clearance="FAIL")
    pairs[49] = _make_pair(490, cand_valid=False)  # above 470 ms

    res = compute_minimum_witness(pairs)
    jsonschema.validate(res, minimum_schema)
    assert res["status"] == "CONFIRMED"
    assert res["duration_us"] == 470_000
    assert res["unresolved_duration_us"] == [490_000]


def test_duplicate_lower_duration_treated_as_unresolved(minimum_schema: dict[str, Any]) -> None:
    pairs = _full_grid_passing()
    pairs[47] = _make_pair(470, ref_overall="PASS", cand_clearance="FAIL")
    pairs.append(_make_pair(300, ref_overall="PASS", cand_clearance="PASS"))

    res = compute_minimum_witness(pairs)
    jsonschema.validate(res, minimum_schema)
    assert res["status"] == "UNRESOLVED"
    assert res["duration_us"] == 470_000
    assert res["unresolved_duration_us"] == [300_000]


def test_none_and_unresolved_without_eligible_witness(minimum_schema: dict[str, Any]) -> None:
    # 1. All 51 points conclusively non-regressing -> NONE
    all_pass = _full_grid_passing()
    res_none = compute_minimum_witness(all_pass)
    jsonschema.validate(res_none, minimum_schema)
    assert res_none["status"] == "NONE"
    assert res_none["duration_us"] is None
    assert res_none["unresolved_duration_us"] == []
    assert "3.70 s" in res_none["label"]
    assert "0..500 ms" in res_none["label"]
    assert "10 ms" in res_none["label"]

    # 2. No eligible case, but one unresolved point -> UNRESOLVED with duration_us=None
    with_gap = [p for p in all_pass if p["duration_us"] != 310_000]
    res_unres = compute_minimum_witness(with_gap)
    jsonschema.validate(res_unres, minimum_schema)
    assert res_unres["status"] == "UNRESOLVED"
    assert res_unres["duration_us"] is None
    assert res_unres["unresolved_duration_us"] == [310_000]


def test_should_refine_shorter_neighbor_guard_proximity() -> None:
    # 470 ms candidate clearance -3.972 mm is within 2x guard (4.0 mm) of zero -> trigger!
    min_close = _make_pair(470, ref_overall="PASS", cand_clearance="FAIL", cand_clearance_m=-0.003972)
    nb_clear = _make_pair(460, ref_overall="PASS", cand_clearance="PASS", cand_clearance_m=0.023433)
    trigger, reason = should_refine_shorter_neighbor(min_close, nb_clear)
    assert trigger is True
    assert reason is not None and "d0470" in reason

    # Both far from guard -> do not trigger
    min_far = _make_pair(500, ref_overall="PASS", cand_clearance="FAIL", cand_clearance_m=-0.093227)
    nb_far = _make_pair(490, ref_overall="PASS", cand_clearance="PASS", cand_clearance_m=0.050)
    trigger_far, reason_far = should_refine_shorter_neighbor(min_far, nb_far)
    assert trigger_far is False
    assert reason_far is None

    # Neighbor close to guard (+3.5 mm) -> trigger!
    nb_close = _make_pair(490, ref_overall="PASS", cand_clearance="PASS", cand_clearance_m=0.0035)
    trigger_nb, reason_nb = should_refine_shorter_neighbor(min_far, nb_close)
    assert trigger_nb is True
    assert reason_nb is not None and "d0490" in reason_nb
