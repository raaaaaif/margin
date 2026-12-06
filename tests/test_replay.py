"""Gate G09: Native comparison DB subprocess export, readback, independent clearance check, compact, and schematic."""

from __future__ import annotations

import shutil
from pathlib import Path

import elodin.db as edb
import elodin.ui as ui
import numpy as np
import pytest

import schematic
from margin.cli import EXIT_INCOMPATIBLE, EXIT_INVALID, EXIT_OK, main as cli_main
from margin.model import BOUNDARY_HALF_WIDTH_M, EXCLUSION_RADIUS_M, HORIZON_US
from margin.replay import build_editor_argv, export_comparison_db
from margin.runtime import REPO_ROOT, allocate_port_block


@pytest.fixture(scope="module")
def incident_500_for_replay(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("replay_src") / "incident"
    rc = cli_main(["run", "--duration-ms", "500", "--out", str(out_dir)])
    assert rc == EXIT_OK
    return out_dir


def test_schematic_builds_and_roundtrips_kdl() -> None:
    s = schematic.build()
    assert isinstance(s, ui.Schematic)
    kdl = s.emit_kdl()
    assert kdl.strip()

    # Round-trip parse through Elodin's native KDL parser
    reparsed = ui.from_kdl(kdl)
    assert isinstance(reparsed, ui.Schematic)
    assert len(reparsed.emit_kdl()) > 0

    for expected_token in (
        "ENU",
        "ref.world_pos",
        "cand.world_pos",
        "ref.clearance_m, cand.clearance_m",
        "ref.source_age_ms, cand.source_age_ms",
        "ref.y_m, cand.y_m",
        "corridor.wall_plus_pos",
        "corridor.wall_minus_pos",
        "margin.event",
    ):
        assert expected_token in kdl, f"missing {expected_token!r} in emitted KDL"


def test_comparison_db_export_verify_compact_and_independent_reopen(
    incident_500_for_replay: Path,
    tmp_path: Path,
) -> None:
    db_dest = tmp_path / "comparison_d0500"
    receipt = export_comparison_db(incident_500_for_replay, 500, output_db=db_dest)

    assert receipt["case_id"] == "d0500"
    assert receipt["pair_classification"] == "CLEARANCE_REGRESSION"
    assert receipt["has_repair"] is True
    assert receipt["verified_pre_compact"] is True
    assert receipt["verified_post_compact"] is True
    assert db_dest.is_dir()

    # Compaction must reclaim sparse preallocation dramatically
    before_bytes = receipt["size_before_compact"]["apparent_bytes"]
    after_bytes = receipt["size_after_compact"]["apparent_bytes"]
    assert after_bytes < before_bytes
    assert after_bytes < 50 * 1024 * 1024  # < 50 MiB compacted

    # Independent reopen of final compacted DB in this test process
    dt_us = 2000
    expected_ts = np.arange(0, HORIZON_US + 1, dt_us, dtype=np.int64)
    port = allocate_port_block(4)
    addr = f"127.0.0.1:{port}"
    with edb.Server.start(str(db_dest), addr=addr):
        with edb.Client.connect(addr) as client:
            assert client.earliest_timestamp() == 0

            stop_us = HORIZON_US + dt_us
            ts_ref, pos_ref = client.time_series("ref.world_pos", 0, stop_us)
            ts_cand, pos_cand = client.time_series("cand.world_pos", 0, stop_us)
            ts_rep, pos_rep = client.time_series("repair.world_pos", 0, stop_us)
            assert np.array_equal(ts_ref, expected_ts)
            assert np.array_equal(ts_cand, expected_ts)
            assert np.array_equal(ts_rep, expected_ts)
            assert pos_ref.shape == (6001, 7)
            assert pos_cand.shape == (6001, 7)
            assert pos_rep.shape == (6001, 7)

            # Independent clearance recomputation from persisted DB poses (y = index 5)
            clr_ref_from_pose = BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M - np.abs(pos_ref[:, 5])
            clr_cand_from_pose = BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M - np.abs(pos_cand[:, 5])
            clr_rep_from_pose = BOUNDARY_HALF_WIDTH_M - EXCLUSION_RADIUS_M - np.abs(pos_rep[:, 5])

            _, db_clr_ref = client.time_series("ref.clearance_m", 0, stop_us)
            _, db_clr_cand = client.time_series("cand.clearance_m", 0, stop_us)
            assert float(np.max(np.abs(clr_ref_from_pose - db_clr_ref))) <= 1e-12
            assert float(np.max(np.abs(clr_cand_from_pose - db_clr_cand))) <= 1e-12
            assert float(np.min(clr_ref_from_pose)) == pytest.approx(0.1165458, abs=1e-4)
            assert float(np.min(clr_cand_from_pose)) == pytest.approx(-0.0932265, abs=1e-4)
            assert float(np.max(np.abs(pos_ref - pos_rep))) <= 1e-8

            # Verify post-recovery source-age divergence and 14 ms fresh obs at worst excursion (5.214 s)
            _, age_ref = client.time_series("ref.source_age_ms", 0, stop_us)
            _, age_cand = client.time_series("cand.source_age_ms", 0, stop_us)
            _, obs_cand = client.time_series("cand.applied_obs_id", 0, stop_us)

            idx_4212 = 4_212_000 // dt_us
            idx_4214 = 4_214_000 // dt_us
            idx_5214 = 5_214_000 // dt_us
            assert age_ref[idx_4212] == pytest.approx(532.0, abs=1e-9)
            assert age_cand[idx_4212] == pytest.approx(532.0, abs=1e-9)
            assert age_ref[idx_4214] == pytest.approx(14.0, abs=1e-9)
            assert age_cand[idx_4214] == pytest.approx(514.0, abs=1e-9)
            assert obs_cand[idx_5214] == 260
            assert age_cand[idx_5214] == pytest.approx(14.0, abs=1e-9)

            # Verify milestone event messages
            msgs = client.get_msgs("margin.event", 0, HORIZON_US)
            kinds = [payload["kind"] for _, payload in msgs]
            assert "mission_start" in kinds
            assert "pause_start" in kinds
            assert "worker_recovery" in kinds
            assert "cand_first_crossing" in kinds
            assert "ref_worst_clearance" in kinds
            assert "cand_worst_clearance" in kinds


def test_cli_replay_no_editor_scan_layout_and_error_codes(
    incident_500_for_replay: Path,
    tmp_path: Path,
) -> None:
    # 1. CLI replay --no-editor on incident directory
    rc = cli_main(["replay", str(incident_500_for_replay), "--duration-ms", "500", "--no-editor"])
    assert rc == EXIT_OK
    assert (incident_500_for_replay / "replay" / "d0500").is_dir()
    assert (incident_500_for_replay / "replay" / "d0500_replay_receipt.json").is_file()

    # 2. Scan-like layout (`runs/<run_id>/margin/...`) without incident_manifest.json
    scan_dir = tmp_path / "scan_layout"
    shutil.copytree(
        incident_500_for_replay / "reference" / "margin",
        scan_dir / "runs" / "d0500-reference-h2000-a00" / "margin",
    )
    shutil.copytree(
        incident_500_for_replay / "candidate" / "margin",
        scan_dir / "runs" / "d0500-candidate-h2000-a00" / "margin",
    )
    rc_scan = cli_main(["replay", str(scan_dir), "--duration-ms", "500", "--no-editor"])
    assert rc_scan == EXIT_OK
    assert (scan_dir / "replay" / "d0500").is_dir()

    # 3. Incompatible duration or path traversal -> exit code 3
    assert (
        cli_main(["replay", str(incident_500_for_replay), "--duration-ms", "400", "--no-editor"])
        == EXIT_INCOMPATIBLE
    )
    assert cli_main(["replay", "../escape", "--duration-ms", "500", "--no-editor"]) == EXIT_INCOMPATIBLE

    # 4. Corrupt evidence -> exit code 2
    corrupt_scan = tmp_path / "corrupt_scan"
    shutil.copytree(scan_dir / "runs", corrupt_scan / "runs")
    t_path = corrupt_scan / "runs" / "d0500-candidate-h2000-a00" / "margin" / "trace.csv"
    t_path.write_text(t_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert (
        cli_main(["replay", str(corrupt_scan), "--duration-ms", "500", "--no-editor"])
        == EXIT_INVALID
    )

    # 5. Editor argv array check (no shell string)
    argv = build_editor_argv(incident_500_for_replay / "replay" / "d0500")
    assert isinstance(argv, list)
    assert argv[1:4] == ["editor", "--read-only", "--schematic"]
    assert Path(argv[4]) == (REPO_ROOT / "schematic.py").resolve()
