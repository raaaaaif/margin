"""V4 Frontier verification tests: dSNR, JAX FP32/INT8 Aleph neural bench, Elodin Foundry receipts, and plots_fast."""

from __future__ import annotations

import json
import math
from pathlib import Path

from margin.aleph_bench import (
    ALEPH_BENCH_SCHEMA_ID,
    simulate_fast_rollout,
    train_temporal_guidance_net,
)
from margin.aleph_world import build_aleph_world
from margin.analysis import analyze_pair_drift, load_strict_json
from margin.report import FAST_PLOT_SCHEMA_ID, build_pages_bundle, export_report
from margin.runtime import REPO_ROOT


def test_aleph_world_builds_on_native_elodin() -> None:
    world, system = build_aleph_world(2000)
    assert world is not None
    assert system is not None


def test_fast_rollout_matches_native_elodin_sub_millimeter() -> None:
    ref = simulate_fast_rollout(policy="latest", duration_us=500_000)
    cand = simulate_fast_rollout(policy="fifo", duration_us=500_000)
    assert abs(ref["clearance_m"] - 0.11654581543404302) < 1e-4
    assert abs(cand["clearance_m"] - (-0.09322650616722827)) < 1e-4
    assert ref["passed"] is True
    assert cand["passed"] is False


def test_temporal_guidance_net_training_and_int8_quantization() -> None:
    net = train_temporal_guidance_net(seed=42, steps=220)
    m = net.metrics
    assert m["val_r2_fp32"] > 0.995
    assert m["val_r2_int8"] > 0.995
    assert m["int8_vs_fp32_rmse_mps2"] < 0.03
    assert m["weight_compression_ratio"] > 3.0
    assert m["layer_sqnr_db"]["mean_db"] > 40.0
    assert m["zero_equilibrium_bias_mps2"] == 0.0


def test_committed_aleph_foundry_bench_is_portable_and_verified() -> None:
    path = REPO_ROOT / "cases" / "aleph_foundry_bench.json"
    assert path.is_file()
    raw = path.read_text(encoding="utf-8")
    for forbidden in ("/Users/", "/home/", "/tmp/", "/private/", "file://"):
        assert forbidden not in raw, f"machine-specific path leaked: {forbidden}"

    bench = load_strict_json(path)
    assert bench["schema"] == ALEPH_BENCH_SCHEMA_ID
    assert len(bench["scenarios"]) == 8

    by_id = {s["scenario_id"]: s for s in bench["scenarios"]}
    assert by_id["pd_latest_500"]["overall"] == "PASS"
    assert by_id["pd_fifo_500"]["overall"] == "FAIL"
    assert by_id["pd_fifo_500"]["dsnr"]["drain_window_dsnr"] < 0.25
    assert by_id["pd_fifo_500"]["dsnr"]["drain_phase_reversal_pct"] > 65.0

    assert by_id["neural_fp32_latest"]["overall"] == "PASS"
    assert by_id["neural_fp32_fifo"]["overall"] == "FAIL"
    assert by_id["neural_int8_latest"]["overall"] == "PASS"
    assert by_id["neural_int8_drift_fifo"]["overall"] == "FAIL"
    assert by_id["neural_int8_drift_fifo"]["clearance_mm"] < 0.0
    assert by_id["neural_int8_recal_latest"]["overall"] == "PASS"
    assert by_id["foundry_repaired_fifo"]["overall"] == "PASS"
    assert by_id["foundry_repaired_fifo"]["clearance_mm"] > 150.0

    # Foundry Auto-Ontology, Optimizer & Verifier receipts
    ont = bench["foundry"]["ontology_audit"]
    assert ont["strict_estimate_only_verified"] is True
    assert ont["truth_leak_count"] == 0
    assert ont["unspawned_components_count"] == 0

    synth_nv = bench["foundry"]["controller_synthesis"]["native_verified"]
    assert synth_nv["d0500_fifo_overall"] == "PASS"
    assert synth_nv["d0000_nominal_overall"] == "PASS"
    assert synth_nv["d0500_fifo_improvement_mm"] > 250.0

    ver_reps = bench["foundry"]["verifier_reports"]
    assert len(ver_reps) >= 2
    for rep in ver_reps:
        assert rep["passed"] is True
        assert rep["checks_passed"] == rep["checks_total"] == 5


def test_dsnr_and_fast_plot_bundle_from_real_incident(tmp_path: Path) -> None:
    incident = REPO_ROOT / "out" / "incident"
    if not (incident / "incident_manifest.json").is_file():
        return

    drift = analyze_pair_drift(incident / "reference", incident / "candidate")
    assert drift["valid"] is True
    assert drift["dsnr"]["reference"]["drain_window_dsnr"] > 1.0
    assert drift["dsnr"]["candidate"]["drain_window_dsnr"] < 0.25
    assert drift["dsnr"]["candidate"]["drain_phase_reversal_pct"] > 65.0

    rep_dir = tmp_path / "rep"
    export_report(incident, report_dir=rep_dir)
    fast_path = rep_dir / "plots_fast" / "d0500.json"
    v2_path = rep_dir / "plots" / "d0500.json"
    assert fast_path.is_file()
    assert fast_path.stat().st_size < v2_path.stat().st_size * 0.35

    fast = load_strict_json(fast_path)
    assert fast["schema"] == FAST_PLOT_SCHEMA_ID
    assert (rep_dir / "aleph_bench.json").is_file()
    assert (rep_dir / "aleph_ui.js").is_file()
    assert (rep_dir / "lab.js").is_file()
    assert (rep_dir / "_headers").is_file()

    # Exact minimum clearance must survive compact packing verbatim
    cand_fast = next(v for v in fast["variants"] if v["role"] == "candidate")
    assert math.isclose(
        min(cand_fast["trace_fast"]["c"]),
        fast["summaries"]["candidate"]["metrics"]["clearance_m"],
        abs_tol=1e-12,
    )

    pages_dir = tmp_path / "pages"
    bundle = build_pages_bundle(rep_dir, pages_dir)
    assert not (pages_dir / "plots").exists()
    assert (pages_dir / "plots_fast" / "d0500.json").is_file()
    assert (pages_dir / "_headers").is_file()
    assert bundle["total_bytes"] < 2 * 1024 * 1024
