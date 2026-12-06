"""V3 Frontier backend tests: stored-reference drift regression, AoI excess, and live db-client streaming."""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import elodin.db as edb
import numpy as np
import pytest

from margin.analysis import DRIFT_THRESHOLD_M, analyze_pair_drift
from margin.cli import EXIT_INCOMPATIBLE, EXIT_OK, main as cli_main
from margin.model import HORIZON_US
from margin.replay import build_live_editor_argv, stream_live_comparison
from margin.runtime import REPO_ROOT


@pytest.fixture(scope="module")
def native_d0000_and_d0500(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Return real native Elodin v0.22.0 d0000 and d0500 incident dirs (reusing out/scan_release if present)."""
    scan_rel = REPO_ROOT / "out" / "scan_release"
    if (scan_rel / "scan_summary.json").is_file():
        return scan_rel, scan_rel

    base = tmp_path_factory.mktemp("v3_frontier")
    inc0 = base / "inc_0000"
    inc500 = base / "inc_0500"
    assert cli_main(["run", "--duration-ms", "0", "--out", str(inc0)]) == EXIT_OK
    assert cli_main(["run", "--duration-ms", "500", "--out", str(inc500)]) == EXIT_OK
    return inc0, inc500


def _pair_roots(source_dir: Path, duration_ms: int) -> tuple[Path, Path]:
    if (source_dir / "scan_summary.json").is_file():
        cid = f"d{duration_ms:04d}"
        return (
            source_dir / "runs" / f"{cid}-reference-h2000-a00",
            source_dir / "runs" / f"{cid}-candidate-h2000-a00",
        )
    ref_name = "nominal" if duration_ms == 0 else "reference"
    return source_dir / ref_name, source_dir / "candidate"


def test_stored_reference_drift_zero_on_nominal_and_breach_on_500ms(
    native_d0000_and_d0500: tuple[Path, Path],
) -> None:
    src0, src500 = native_d0000_and_d0500

    # 1. Nominal (0 ms pause) must have exact ZERO_DRIFT and 0.00 ms*s staleness excess
    r0, c0 = _pair_roots(src0, 0)
    d0 = analyze_pair_drift(r0, c0)
    assert d0["valid"] is True
    assert d0["drift_status"] == "ZERO_DRIFT"
    assert d0["drift_flagged"] is False
    assert d0["max_pos_drift_m"] == pytest.approx(0.0, abs=1e-12)
    assert d0["post_recovery_staleness_excess_ms_s"] == pytest.approx(0.0, abs=1e-12)
    assert d0["first_control_divergence_us"] is None
    assert d0["first_drift_flag_us"] is None
    assert d0["stl_robustness"]["reference"]["rho_min"] > 0.0
    assert d0["stl_robustness"]["candidate"]["rho_min"] > 0.0

    # 2. Headline 500 ms incident must flag DRIFT_BREACH with exact divergence causality
    r500, c500 = _pair_roots(src500, 500)
    d500 = analyze_pair_drift(r500, c500)
    assert d500["valid"] is True
    assert d500["drift_status"] == "DRIFT_BREACH"
    assert d500["drift_flagged"] is True
    assert d500["ref_peak_guidance_age_ms"] == pytest.approx(520.0, abs=1e-9)
    assert d500["cand_peak_guidance_age_ms"] == pytest.approx(520.0, abs=1e-9)
    assert d500["first_control_divergence_us"] == 4_214_000
    assert d500["first_control_divergence_obs_ref"] == 210
    assert d500["first_control_divergence_obs_cand"] == 185
    assert d500["first_drift_flag_us"] == 4_372_000  # 610 ms before wall breach at 4.982 s!
    assert d500["max_pos_drift_m"] == pytest.approx(0.2809, abs=1e-3)
    assert d500["clearance_loss_m"] == pytest.approx(0.2098, abs=1e-3)
    assert d500["cand_peak_queue_depth"] == 25
    assert d500["ref_peak_queue_depth"] == 1
    assert d0["cand_peak_queue_depth"] == 0
    assert d500["ref_recovery_snap_ms"] == pytest.approx(14.0, abs=1e-6)
    assert d500["fifo_backlog_drain_ms"] == pytest.approx(162.0, abs=1e-6)
    assert d500["post_recovery_staleness_excess_ms_s"] == pytest.approx(52.88, abs=0.05)
    assert d500["stl_robustness"]["reference"]["rho_min"] > 0.0
    assert d500["stl_robustness"]["candidate"]["rho_min"] < 0.0


def test_subthreshold_drift_detected_before_wall_breach_when_full_scan_present() -> None:
    scan_rel = REPO_ROOT / "out" / "scan_release"
    if not (scan_rel / "scan_summary.json").is_file():
        pytest.skip("full 66-pair scan not materialized in this workspace")
    r460, c460 = _pair_roots(scan_rel, 460)
    d460 = analyze_pair_drift(r460, c460)
    assert d460["valid"] is True
    assert d460["classification"] == "BOTH_PASS"
    assert d460["drift_status"] == "DRIFT_SUBTHRESHOLD"
    assert d460["drift_flagged"] is True
    assert d460["max_pos_drift_m"] > 0.15  # 183.9 mm silent trajectory drift while passing!
    assert d460["clearance_loss_m"] > 0.08  # 93.1 mm clearance erosion before 470 ms cliff!


def test_live_db_client_streaming_ingests_drift_queue_and_alerts(
    native_d0000_and_d0500: tuple[Path, Path],
) -> None:
    _, src500 = native_d0000_and_d0500

    # Verify live editor argv format (no --read-only, passes live host:port)
    live_argv = build_live_editor_argv("127.0.0.1:2290")
    assert live_argv[1:3] == ["editor", "--schematic"]
    assert Path(live_argv[3]) == (REPO_ROOT / "schematic.py").resolve()
    assert live_argv[4] == "127.0.0.1:2290"

    # Stream into a live edb.Server while an independent client reads back live series & alerts
    observed: dict[str, Any] = {}

    def _inspect_live_server(addr: str) -> None:
        observed["addr"] = addr

    res = stream_live_comparison(
        src500,
        500,
        speed=80.0,
        start_s=3.5,
        launch_editor=False,
        on_ready=_inspect_live_server,
    )
    assert res["case_id"] == "d0500"
    assert res["pair_classification"] == "CLEARANCE_REGRESSION"
    assert res["rows_streamed"] == (HORIZON_US - 3_500_000) // 2000 + 1
    assert res["messages_sent"] >= 6  # pause, ref_worst, recovery, 1st_div, drift_flag, crossing, cand_worst
    assert res["drift"]["drift_status"] == "DRIFT_BREACH"
    assert observed["addr"] == res["live_addr"]

    # Also test streaming into an externally managed edb.Server (`--live-addr`) and reading back directly
    with tempfile.TemporaryDirectory(prefix="margin_ext_live_") as tmp_dir:
        from margin.runtime import allocate_port_block

        addr = f"127.0.0.1:{allocate_port_block(4)}"
        with edb.Server.start(str(Path(tmp_dir) / "db"), addr=addr):
            rc = cli_main(
                [
                    "replay",
                    str(src500),
                    "--duration-ms",
                    "500",
                    "--live",
                    "--no-editor",
                    "--speed",
                    "80",
                    "--start-s",
                    "3.6",
                    "--live-addr",
                    addr,
                ]
            )
            assert rc == EXIT_OK

            with edb.Client.connect(addr) as sub:
                stop_us = HORIZON_US + 2000
                ts_d, drift_pos = sub.time_series("drift.pos_m", 3_600_000, stop_us)
                _, q_depth = sub.time_series("cand.queue_depth", 3_600_000, stop_us)
                msgs = sub.get_msgs("margin.event", 3_600_000, HORIZON_US)

                assert len(ts_d) == (HORIZON_US - 3_600_000) // 2000 + 1
                assert float(np.max(drift_pos)) == pytest.approx(0.2809, abs=1e-3)
                assert int(np.max(q_depth)) == 25
                kinds = [p["kind"] for _, p in msgs]
                assert "first_control_divergence" in kinds
                assert "drift_threshold_flagged" in kinds
                assert "cand_first_crossing" in kinds
                assert "cand_worst_clearance" in kinds


def test_cli_replay_live_argument_validation(
    native_d0000_and_d0500: tuple[Path, Path],
) -> None:
    _, src500 = native_d0000_and_d0500
    assert (
        cli_main(
            [
                "replay",
                str(src500),
                "--duration-ms",
                "500",
                "--live",
                "--no-editor",
                "--speed",
                "0",
            ]
        )
        == EXIT_INCOMPATIBLE
    )
    assert (
        cli_main(
            [
                "replay",
                str(src500),
                "--duration-ms",
                "500",
                "--live",
                "--no-editor",
                "--start-s",
                "15.0",
            ]
        )
        == EXIT_INCOMPATIBLE
    )
