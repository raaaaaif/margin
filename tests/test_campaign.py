"""Gate G10 & G12: Campaign plan materialization, native MC helper, collector checks, and CLI guardrails."""

from __future__ import annotations

import csv
import json
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from margin.campaign import (
    CAMPAIGN_SEED,
    SCAN_SUMMARY_SCHEMA_ID,
    GridPairSpec,
    collect_campaign_pairs,
    compute_campaign_timeout_s,
    load_experiment_grid,
    materialize_campaign_plan,
    run_scan,
)
from margin.cli import EXIT_INCOMPATIBLE, EXIT_INVALID, EXIT_OK, main as cli_main
from margin.model import CaseValidationError
from margin.runtime import REPO_ROOT


@pytest.fixture(scope="module")
def case_schema() -> dict[str, Any]:
    return json.loads((REPO_ROOT / "contracts" / "case.schema.json").read_text(encoding="utf-8"))


def test_load_experiment_grid_and_timeout_formula() -> None:
    grid = load_experiment_grid()
    assert len(grid) == 66
    coarse = [g for g in grid if g.stage == "coarse"]
    min_grid = [g for g in grid if g.stage == "minimum_grid"]
    assert len(coarse) == 41
    assert len(min_grid) == 25
    assert [g.duration_us for g in coarse] == list(range(0, 800_001, 20_000))
    assert [g.duration_us for g in min_grid] == list(range(10_000, 500_000, 20_000))
    assert grid[0].case_id == "d0000" and grid[-1].case_id == "d0800"
    assert all(g.reference_policy == "latest" and g.candidate_policy == "fifo" for g in grid)

    # Measured timeout formula: max(30, ceil(3 * observed_probe_wall_s))
    assert compute_campaign_timeout_s(0.4) == 30
    assert compute_campaign_timeout_s(10.0) == 30
    assert compute_campaign_timeout_s(10.1) == 31
    assert compute_campaign_timeout_s(15.0) == 45
    with pytest.raises(CaseValidationError):
        compute_campaign_timeout_s(-1.0)
    with pytest.raises(CaseValidationError):
        compute_campaign_timeout_s(float("nan"))


def test_materialize_full_66_pair_plan_and_campaign_toml(
    tmp_path: Path,
    case_schema: dict[str, Any],
) -> None:
    out_dir = tmp_path / "plan_test"
    grid = load_experiment_grid()
    info = materialize_campaign_plan(out_dir, grid, timeout_s=30)

    # 1. Exactly 132 immutable case files under out_dir/cases/, all schema-valid
    case_files = sorted(info["cases_dir"].glob("*.json"))
    assert len(case_files) == 132
    d0000_ref = json.loads(
        (info["cases_dir"] / "d0000-reference-h2000-a00.json").read_text(encoding="utf-8")
    )
    assert d0000_ref["role"] == "reference" and d0000_ref["policy"] == "latest"
    for cf in case_files:
        obj = json.loads(cf.read_text(encoding="utf-8"))
        jsonschema.validate(obj, case_schema)

    # 2. plan.csv schema, seed, ordering (Stage 1 coarse 82 rows then Stage 2 minimum_grid 50 rows)
    with info["plan_csv"].open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["run_id", "seed", "meta.case_file", "meta.pair_id", "meta.role"]
    assert len(rows) == 133  # header + 132 rows
    run_ids = [r[0] for r in rows[1:]]
    assert len(set(run_ids)) == 132
    for row in rows[1:]:
        assert row[1] == str(CAMPAIGN_SEED)
        cf_path = Path(row[2])
        assert cf_path.is_absolute() and cf_path.is_file()
        cf_path.relative_to(out_dir.resolve())
        assert row[4] in ("reference", "candidate")

    # First 82 rows are Stage 1 coarse (0..800 step 20), next 50 are Stage 2 minimum_grid (10..490 step 20)
    assert rows[1][0] == "d0000-reference-h2000-a00"
    assert rows[82][0] == "d0800-candidate-h2000-a00"
    assert rows[83][0] == "d0010-reference-h2000-a00"
    assert rows[132][0] == "d0490-candidate-h2000-a00"

    # 3. campaign.toml exact v0.22.0 native settings
    cfg = tomllib.loads(info["campaign_toml"].read_text(encoding="utf-8"))
    assert cfg["workers"] == 2
    assert cfg["timeout"] == "30s"
    assert cfg["retries"] == 0
    assert cfg["continue_on_error"] is True
    assert cfg["fail_on_run_errors"] is False
    assert cfg["scratch_dir"] == "off"
    assert cfg["resources"]["bind_ip"] == "127.0.0.1"
    assert cfg["resources"]["db_port"] == "auto"
    assert cfg["resources"]["ports"] == {}
    assert cfg["retention"]["keep_run_db"] == "never"
    assert cfg["retention"]["compact_run_db"] is True
    assert cfg["retention"]["prune_on_pass"] == []
    assert cfg["retention"]["prune_on_fail"] == []
    assert Path(cfg["hooks"]["post_run"]).resolve() == (REPO_ROOT / "hooks" / "score.py").resolve()


def test_small_real_native_2_pair_campaign_collector_and_overwrite_guard(tmp_path: Path) -> None:
    """Real native `elodin monte-carlo run` 2-pair scan + repair + refinements + collector negative checks."""
    mini_grid = [
        GridPairSpec("d0000", 0, "coarse", "latest", "fifo"),
        GridPairSpec("d0500", 500_000, "coarse", "latest", "fifo"),
    ]
    out_dir = tmp_path / "mini_scan"

    summary, rc = run_scan(
        out_dir,
        grid=mini_grid,
        workers=2,
        run_repair=True,
        run_refinements=True,
        verbose=False,
    )
    # Because 10..490 ms are not in this 2-pair subset, minimum is UNRESOLVED and minimum refinement
    # MUST NOT be fabricated -> run_scan returns EXIT_INVALID (2) while writing valid scan_summary.json.
    assert rc == EXIT_INVALID
    assert (out_dir / "scan_summary.json").is_file()
    assert summary["schema"] == SCAN_SUMMARY_SCHEMA_ID
    assert summary["default_case_id"] == "d0500"
    assert summary["onset_us"] == 3_700_000
    assert summary["evidence_mode"] == "modeled_timing"

    counts = summary["execution_counts"]
    assert counts["sweep_pairs"] == 2
    assert counts["sweep_branches"] == 4
    assert counts["repair_branches"] == 1
    assert counts["refinement_branches"] == 3  # d0000 nominal + d0500 ref/cand; NO fabricated minimum!
    assert counts["conditional_neighbor_refinements"] == 0
    assert counts["total_executed_branches"] == 8

    # Pairs verified
    by_id = {p["case_id"]: p for p in summary["pairs"]}
    assert by_id["d0000"]["classification"] == "BOTH_PASS"
    assert by_id["d0000"]["reference_overall"] == "PASS"
    assert by_id["d0000"]["candidate_overall"] == "PASS"
    assert by_id["d0000"]["reference_max_guidance_age_us"] == 20_000
    assert by_id["d0500"]["classification"] == "CLEARANCE_REGRESSION"
    assert by_id["d0500"]["reference_overall"] == "PASS"
    assert by_id["d0500"]["candidate_overall"] == "FAIL"
    assert by_id["d0500"]["candidate_clearance_m"] == pytest.approx(-0.0932265, abs=1e-4)
    assert by_id["d0500"]["reference_max_guidance_age_us"] == 520_000
    assert by_id["d0500"]["candidate_max_guidance_age_us"] == 520_000

    # Retention keep_run_db='never' removed db/ while preserving margin/ & post_run_result.json
    for run_rel in (
        by_id["d0000"]["reference_run_dir"],
        by_id["d0000"]["candidate_run_dir"],
        by_id["d0500"]["reference_run_dir"],
        by_id["d0500"]["candidate_run_dir"],
    ):
        rdir = out_dir / run_rel
        assert not (rdir / "db").exists()
        assert (rdir / "margin" / "summary.json").is_file()
        assert (rdir / "post_run_result.json").is_file()

    # Repair repeatability verified
    rep = summary["repair"]
    assert rep is not None
    assert rep["case_id"] == "d0500"
    assert rep["run_dir"] == "repair"
    assert rep["overall"] == "PASS"
    assert rep["repeatability"]["ok"] is True
    assert rep["repeatability"]["max_pos_diff_m"] <= 1e-8
    assert rep["repeatability"]["max_vel_diff_mps"] <= 1e-8
    assert rep["repeatability"]["max_roll_diff_rad"] <= 1e-8
    assert not (out_dir / "repair" / "db").exists()

    # Minimum unresolved on partial grid -> no fabricated minimum refinement!
    assert summary["minimum"]["status"] == "UNRESOLVED"
    assert summary["minimum"]["duration_us"] == 500_000
    assert len(summary["minimum"]["unresolved_duration_us"]) == 49
    assert summary["refinements"]["nominal"]["passed"] is True
    assert summary["refinements"]["nominal"]["lineage_invariant"] is True
    assert summary["refinements"]["nominal"]["clearance_diff_m"] <= 0.001
    assert summary["refinements"]["headline"]["passed"] is True
    assert summary["refinements"]["headline"]["lineage_invariant"] is True
    assert summary["refinements"]["headline"]["max_clearance_diff_m"] <= 0.001
    assert summary["refinements"]["minimum"] is None
    assert summary["refinements"]["minimum_neighbor"] is None

    # Overwrite refusal via CLI returns EXIT_INCOMPATIBLE (3) without touching scan_summary.json
    before_bytes = (out_dir / "scan_summary.json").read_bytes()
    assert cli_main(["scan", "--out", str(out_dir)]) == EXIT_INCOMPATIBLE
    assert (out_dir / "scan_summary.json").read_bytes() == before_bytes

    # Collector check 1: deleting a role catches missing branch even when MC previously exited 0
    missing_role_dir = tmp_path / "missing_role_copy"
    shutil.copytree(out_dir / "runs", missing_role_dir / "runs")
    shutil.rmtree(missing_role_dir / "runs" / "d0500-candidate-h2000-a00")
    recs_miss, _, ok_miss = collect_campaign_pairs(missing_role_dir, mini_grid)
    assert ok_miss is False
    rec_500 = next(r for r in recs_miss if r["case_id"] == "d0500")
    assert rec_500["classification"] == "INVALID"
    assert rec_500["candidate_overall"] == "INVALID"
    assert rec_500["valid"] is False

    # Collector check 2: hook boolean disagreement caught cleanly
    bad_hook_dir = tmp_path / "bad_hook_copy"
    shutil.copytree(out_dir / "runs", bad_hook_dir / "runs")
    hook_path = bad_hook_dir / "runs" / "d0500-candidate-h2000-a00" / "post_run_result.json"
    hook_obj = json.loads(hook_path.read_text(encoding="utf-8"))
    hook_obj["pass"] = True  # falsified hook pass for a failing candidate
    hook_path.write_text(json.dumps(hook_obj) + "\n", encoding="utf-8")
    recs_hook, _, ok_hook = collect_campaign_pairs(bad_hook_dir, mini_grid)
    assert ok_hook is False
    rec_hook_500 = next(r for r in recs_hook if r["case_id"] == "d0500")
    assert rec_hook_500["hooks_ok"] is False
    assert rec_hook_500["valid"] is False


def test_scan_cli_rejects_path_traversal_and_bad_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Path traversal in --out -> exit 3
    bad_out = tmp_path / "nested" / ".." / "escape_scan"
    assert cli_main(["scan", "--out", str(bad_out)]) == EXIT_INCOMPATIBLE
    assert not (tmp_path / "escape_scan").exists()

    # Non-directory --out target -> exit 3
    file_target = tmp_path / "not_a_dir"
    file_target.write_text("occupied", encoding="utf-8")
    assert cli_main(["scan", "--out", str(file_target)]) == EXIT_INCOMPATIBLE

    # Unsupported ELODIN_BACKEND -> exit 3
    monkeypatch.setenv("ELODIN_BACKEND", "jax")
    assert cli_main(["scan", "--out", str(tmp_path / "bad_backend_scan")]) == EXIT_INCOMPATIBLE
    assert not (tmp_path / "bad_backend_scan").exists()
    monkeypatch.delenv("ELODIN_BACKEND", raising=False)


def test_small_2_pair_campaign_returns_exit_ok_when_all_requested_valid(tmp_path: Path) -> None:
    """Structurally complete scan returns EXIT_OK (0) even when candidate physically fails."""
    mini_grid = [
        GridPairSpec("d0000", 0, "coarse", "latest", "fifo"),
        GridPairSpec("d0500", 500_000, "coarse", "latest", "fifo"),
    ]
    out_dir = tmp_path / "mini_ok"
    summary, rc = run_scan(
        out_dir,
        grid=mini_grid,
        workers=2,
        run_repair=True,
        run_refinements=False,
        verbose=False,
    )
    assert rc == EXIT_OK
    assert summary["repair"]["overall"] == "PASS"
    assert summary["repair"]["repeatability"]["ok"] is True
    by_id = {p["case_id"]: p for p in summary["pairs"]}
    assert by_id["d0500"]["classification"] == "CLEARANCE_REGRESSION"
