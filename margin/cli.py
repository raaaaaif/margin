"""MARGIN: Recovery Window CLI (five-command contract)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from margin.runtime import IncompatibleRuntimeError, ensure_cranelift_backend

EXIT_OK = 0
EXIT_VERIFY_CHANGED = 1
EXIT_INVALID = 2
EXIT_INCOMPATIBLE = 3


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="margin",
        description="MARGIN: Recovery Window — Elodin-native observation-worker incident lab",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser(
        "run",
        help="Run reference, FIFO, and a separate repaired-latest attempt for one pause duration",
    )
    p_run.add_argument("--duration-ms", type=int, required=True, help="Pause duration in ms (0..800, step 10)")
    p_run.add_argument("--out", type=Path, required=True, help="Output directory for this run")
    p_run.add_argument("--dt-us", type=int, default=2000, help="Physics time step in us (2000 or 1000)")

    p_scan = sub.add_parser(
        "scan",
        help="Execute the bounded 66-pair native Monte Carlo plan, minimum calculation, and refinements",
    )
    p_scan.add_argument("--out", type=Path, required=True, help="Output directory for scan artifacts")

    p_report = sub.add_parser(
        "report",
        help="Generate static report assets and optionally start a loopback file server",
    )
    p_report.add_argument("scan_dir", type=Path, help="Completed scan (or incident) output directory")
    p_report.add_argument("--serve", action="store_true", help="Serve the generated report on 127.0.0.1")
    p_report.add_argument("--port", type=int, default=0, help="Loopback TCP port (0 = ephemeral)")
    p_report.add_argument("--no-open", action="store_true", help="Do not open a browser tab when serving")

    p_replay = sub.add_parser(
        "replay",
        help="Build/readback/compact a native comparison DB or stream live via db-client into Elodin Editor",
    )
    p_replay.add_argument("source_dir", type=Path, help="Incident or scan directory")
    p_replay.add_argument("--duration-ms", type=int, required=True, help="Case duration in ms")
    p_replay.add_argument("--no-editor", action="store_true", help="Export/stream without launching Editor")
    p_replay.add_argument(
        "--live",
        action="store_true",
        help="Stream canonical frames tick-by-tick into a live Elodin DB + Editor (db-client pattern)",
    )
    p_replay.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Wall-clock playback speed multiplier for --live streaming (default: 1.0)",
    )
    p_replay.add_argument(
        "--start-s",
        type=float,
        default=0.0,
        help="Starting simulation time in seconds for --live streaming (default: 0.0)",
    )
    p_replay.add_argument(
        "--live-addr",
        type=str,
        default=None,
        help="Optional existing host:port of a running elodin-db server to stream into in --live mode",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Rerun the frozen release regression case and verify physical outcome predicate",
    )
    p_verify.add_argument("case_file", type=Path, help="Accepted regression JSON file")
    p_verify.add_argument("--out", type=Path, required=True, help="Fresh output directory for verification runs")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        ensure_cranelift_backend()
    except IncompatibleRuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCOMPATIBLE

    cmd = args.command
    if cmd == "run":
        try:
            from margin.run import cli_run
        except ImportError as exc:
            print(f"error: 'margin run' is not yet implemented ({exc})", file=sys.stderr)
            return EXIT_INCOMPATIBLE
        return cli_run(args)
    if cmd == "scan":
        try:
            from margin.campaign import cli_scan
        except ImportError as exc:
            print(f"error: 'margin scan' is not yet implemented ({exc})", file=sys.stderr)
            return EXIT_INCOMPATIBLE
        return cli_scan(args)
    if cmd == "report":
        try:
            from margin.report import cli_report
        except ImportError as exc:
            print(f"error: 'margin report' is not yet implemented ({exc})", file=sys.stderr)
            return EXIT_INCOMPATIBLE
        return cli_report(args)
    if cmd == "replay":
        try:
            from margin.replay import cli_replay
        except ImportError as exc:
            print(f"error: 'margin replay' is not yet implemented ({exc})", file=sys.stderr)
            return EXIT_INCOMPATIBLE
        return cli_replay(args)
    if cmd == "verify":
        try:
            from margin.run import cli_verify
        except ImportError as exc:
            print(f"error: 'margin verify' is not yet implemented ({exc})", file=sys.stderr)
            return EXIT_INCOMPATIBLE
        return cli_verify(args)

    print(f"error: unknown command {cmd!r}", file=sys.stderr)
    return EXIT_INCOMPATIBLE


if __name__ == "__main__":
    raise SystemExit(main())
