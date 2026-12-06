"""Gates G02 & G08: Real sim_entry.py planning/execution + hooks/score.py under native `elodin monte-carlo run`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hooks.score import post_run
from margin.analysis import classify_pair, load_strict_json, validate_and_score_run_dir
from margin.model import make_case_dict
from margin.runtime import REPO_ROOT, resolve_tool_binary


def _tool_env(*, planning: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    tools_bin = str((REPO_ROOT / ".tools" / "bin").resolve())
    venv_bin = str(Path(sys.executable).resolve().parent)
    env["PATH"] = f"{venv_bin}{os.pathsep}{tools_bin}{os.pathsep}{env.get('PATH', '')}"
    if planning:
        env["ELODIN_MONTE_CARLO_PLANNING"] = "1"
        env.pop("ELODIN_MC_PARAMS_JSON", None)
        env.pop("ELODIN_MC_META_JSON", None)
    else:
        env.pop("ELODIN_MONTE_CARLO_PLANNING", None)
    return env


def test_real_sim_entry_planning_mode_emits_recipe_without_meta(tmp_path: Path) -> None:
    """Gate G02: sim_entry.py handles planning & params cleanly with NO case metadata."""
    sim_entry = REPO_ROOT / "sim_entry.py"
    assert sim_entry.is_file()

    env = _tool_env(planning=True)
    recipe_dir = tmp_path / "recipe_out"
    recipe_dir.mkdir(parents=True, exist_ok=True)

    proc_plan = subprocess.run(
        [sys.executable, str(sim_entry), "plan", str(recipe_dir)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc_plan.returncode == 0, (
        f"sim_entry.py plan failed:\nSTDOUT:\n{proc_plan.stdout}\nSTDERR:\n{proc_plan.stderr}"
    )
    assert (recipe_dir / "s10.toml").is_file(), "expected native recipe s10.toml in plan dir"
    assert not (recipe_dir / "margin").exists(), "planning mode must not finalize run evidence"

    proc_params = subprocess.run(
        [sys.executable, str(sim_entry), "params"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc_params.returncode == 0, (
        f"sim_entry.py params failed:\nSTDOUT:\n{proc_params.stdout}\nSTDERR:\n{proc_params.stderr}"
    )
    parsed = json.loads(proc_params.stdout or "{}")
    assert isinstance(parsed, dict)


def test_real_native_monte_carlo_run_with_score_hook_and_retention(tmp_path: Path) -> None:
    """Gate G08: Real `elodin monte-carlo run sim_entry.py` + `hooks/score.py` + keep_run_db='never'."""
    sim_entry = (REPO_ROOT / "sim_entry.py").resolve()
    score_hook = (REPO_ROOT / "hooks" / "score.py").resolve()
    assert sim_entry.is_file() and score_hook.is_file()

    cases_dir = tmp_path / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    ref_case = make_case_dict(role="reference", duration_us=500_000, physics_dt_us=2000)
    cand_case = make_case_dict(role="candidate", duration_us=500_000, physics_dt_us=2000)
    ref_case_path = (cases_dir / f"{ref_case['run_id']}.json").resolve()
    cand_case_path = (cases_dir / f"{cand_case['run_id']}.json").resolve()
    ref_case_path.write_text(json.dumps(ref_case, indent=2) + "\n", encoding="utf-8")
    cand_case_path.write_text(json.dumps(cand_case, indent=2) + "\n", encoding="utf-8")

    plan_csv = tmp_path / "plan.csv"
    plan_csv.write_text(
        "\n".join(
            [
                "run_id,seed,meta.case_file,meta.pair_id,meta.role",
                f"{ref_case['run_id']},20261204,{ref_case_path},d0500,reference",
                f"{cand_case['run_id']},20261204,{cand_case_path},d0500,candidate",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    campaign_toml = tmp_path / "campaign.toml"
    campaign_toml.write_text(
        "\n".join(
            [
                "workers = 2",
                'timeout = "60s"',
                "retries = 0",
                "continue_on_error = true",
                "fail_on_run_errors = false",
                'scratch_dir = "off"',
                "",
                "[resources]",
                'bind_ip = "127.0.0.1"',
                'db_port = "auto"',
                "",
                "[resources.ports]",
                "",
                "[retention]",
                'keep_run_db = "never"',
                "compact_run_db = true",
                "prune_on_pass = []",
                "prune_on_fail = []",
                "",
                "[hooks]",
                f'post_run = "{score_hook.as_posix()}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    mc_out = tmp_path / "mc_out"
    elodin_bin = resolve_tool_binary("elodin", REPO_ROOT)
    proc = subprocess.run(
        [
            str(elodin_bin),
            "monte-carlo",
            "run",
            str(sim_entry),
            "--plan",
            str(plan_csv),
            "--campaign",
            str(campaign_toml),
            "--out",
            str(mc_out),
        ],
        env=_tool_env(planning=False),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"elodin monte-carlo run failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    ref_run_dir = mc_out / "runs" / ref_case["run_id"]
    cand_run_dir = mc_out / "runs" / cand_case["run_id"]

    # 1. Verify retention keep_run_db='never' removed db/ while margin/ survived intact!
    for run_dir in (ref_run_dir, cand_run_dir):
        assert not (run_dir / "db").exists(), f"keep_run_db='never' should remove {run_dir / 'db'}"
        for fname in ("case.json", "trace.csv", "events.jsonl", "summary.json"):
            assert (run_dir / "margin" / fname).is_file()

    # 2. Verify authoritative validation & pair classification
    ref_summary = validate_and_score_run_dir(ref_run_dir, check_hashes=True)
    cand_summary = validate_and_score_run_dir(cand_run_dir, check_hashes=True)
    assert ref_summary["valid"] is True and ref_summary["overall"] == "PASS"
    assert cand_summary["valid"] is True and cand_summary["overall"] == "FAIL"
    assert classify_pair(ref_run_dir, cand_run_dir)["classification"] == "CLEARANCE_REGRESSION"

    # 3. Verify native post_run_result.json and native metrics.json populated by hooks/score.py
    ref_hook = load_strict_json(ref_run_dir / "post_run_result.json")
    cand_hook = load_strict_json(cand_run_dir / "post_run_result.json")
    ref_metrics = load_strict_json(ref_run_dir / "metrics.json")
    cand_metrics = load_strict_json(cand_run_dir / "metrics.json")

    assert ref_hook["valid"] is True and ref_hook["pass"] is True
    assert ref_hook["clearance_m"] == pytest.approx(0.1165458, abs=1e-4)
    assert ref_hook["max_guidance_age_us"] == 520_000
    assert ref_metrics["scored_valid"] is True and ref_metrics["scored_pass"] is True

    # Candidate exited 0, yet hooks/score.py explicitly distinguishes valid=True, pass=False!
    assert cand_hook["valid"] is True and cand_hook["pass"] is False
    assert cand_hook["clearance_m"] == pytest.approx(-0.0932265, abs=1e-4)
    assert cand_hook["altitude_margin_m"] > 0.9
    assert cand_hook["tilt_margin_rad"] > 0.2
    assert cand_hook["recovery_position_margin_m"] > 0.05
    assert cand_hook["recovery_speed_margin_mps"] > 0.002
    assert cand_hook["max_guidance_age_us"] == 520_000
    assert cand_metrics["scored_valid"] is True and cand_metrics["scored_pass"] is False


def test_score_hook_rejects_missing_or_corrupt_evidence_without_writing_metrics(tmp_path: Path) -> None:
    empty_run = tmp_path / "empty_run"
    empty_run.mkdir(parents=True)
    res = post_run(SimpleNamespace(run_dir=str(empty_run)))
    assert res == {"valid": False, "pass": False}
    assert not (empty_run / "metrics.json").exists(), "hooks/score.py must never write metrics.json"

    # Also test corrupt SHA-256 on real evidence directory (if out/incident exists, copy margin/ only)
    ref_margin = REPO_ROOT / "out" / "incident" / "reference" / "margin"
    if ref_margin.is_dir():
        import shutil

        corrupt_run = tmp_path / "corrupt_hash_run"
        shutil.copytree(ref_margin, corrupt_run / "margin")
        trace_path = corrupt_run / "margin" / "trace.csv"
        trace_path.write_text(trace_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        res_corrupt = post_run(SimpleNamespace(run_dir=str(corrupt_run)))
        assert res_corrupt == {"valid": False, "pass": False}
        assert not (corrupt_run / "metrics.json").exists()
