# MARGIN: Recovery Window

A flight-software timing validation workbench built on native Elodin `v0.22.0`, starting from the patterns in Elodin's [`examples/monte-carlo`](https://github.com/elodin-sys/elodin/tree/main/examples/monte-carlo) and [`examples/db-client`](https://github.com/elodin-sys/elodin/tree/main/examples/db-client).

## Demo Video and Live Workbench

[![Watch MARGIN: Recovery Window Launch Demo (1080p, 1:52)](docs/demo_poster.png)](https://raaaaaif.github.io/margin/)

[Watch the full uncompressed 1080p launch walkthrough in your browser](https://raaaaaif.github.io/margin/) (3D corridor replay, FIFO queue drain, synchronized drift and observation-age traces, JAX FP32/INT8 Aleph neural bench, Elodin Foundry audit and repair, interactive 500 Hz Live Flight Lab, and native Apple Metal Elodin Editor streaming), open the [live interactive 3D workbench](https://margin-workbench.pages.dev), or grab the raw MP4 directly from the [v1.0.0 release](https://github.com/raaaaaif/margin/releases/download/v1.0.0/margin_v4_launch_demo_1080p.mp4).

## The Problem

On a split-compute flight computer like Elodin Aleph, a hard real-time inner loop (STM32H757 at 500 Hz) depends on a slower Linux/GPU perception or guidance worker (Jetson Orin NX at 50 Hz) communicating over `elodin-db`. When the async worker stalls during a disturbance, queued sensor observations pile up.

Pause that observation worker for 500 ms at `t = 3.70 s` while a lateral wind gust (`3.0 m/s^2 sin^2`, `3.0` to `3.8 s`) pushes a 1.2 kg quadrotor inside a `+/-0.75 m` corridor (`0.18 m` exclusion radius, `+/-0.57 m` center limit). Compare two queue policies:

- `latest` (latest-pending): overwrites the single waiting slot so the worker grabs the newest frame as soon as it wakes up.
- `fifo`: drains every queued frame in arrival order.

During the 500 ms stall, both policies hit the exact same 520 ms peak observation age. A max-latency check cannot tell them apart. Once the worker resumes at `4.200 s`, latest-pending snaps back to live state in 14 ms and clears the corridor wall by `+116.5 mm`. FIFO spends the next 162 ms draining 25 stale snapshots captured during the gust, accumulating `52.88 ms*s` of post-recovery staleness excess (`integral of delta-age dt`). During that drain window, 73% of FIFO's lateral guidance commands point opposite to the stabilizing direction. The resulting wrong-way momentum carries the vehicle through the `-0.75 m` wall at `4.982 s`, reaching `-93.2 mm` penetration at `5.214 s` when the active sensor frame (`obs #260`) is already only 14 ms old.

## Measured Native Results (`Elodin v0.22.0`, `cranelift`, `RK4`)

All numbers below come from native executions on pinned Elodin `v0.22.0+8fd736a` (upstream `8fd736a923e5697ba86418220bebf1914a26f9ed`, Python 3.13.13, macOS arm64, `evidence_mode = modeled_timing`).

| Case (onset 3.70 s) | Latest Clr | FIFO Clr | Peak Drift `\|\|dp\|\|` | Post-Rec AoI Excess | FIFO Drain | Drift Status |
|---|---:|---:|---:|---:|---:|---|
| `d0000` (0 ms nominal) | `+114.330 mm` (PASS) | `+114.330 mm` (PASS) | `0.0 mm` | `0.00 ms*s` | `0 ms` | `ZERO_DRIFT` |
| `d0170` (170 ms early flag) | `+115.8 mm` (PASS) | `+116.2 mm` (PASS) | `10.8 mm` | `6.32 ms*s` | `64 ms` | `DRIFT_SUBTHRESHOLD` |
| `d0460` (460 ms neighbor) | `+116.546 mm` (PASS) | `+23.433 mm` (PASS) | `183.9 mm` | `44.72 ms*s` | `154 ms` | `DRIFT_SUBTHRESHOLD` |
| `d0470` (470 ms witness) | `+116.546 mm` (PASS) | `-3.972 mm` (FAIL) | `206.8 mm` | `47.68 ms*s` | `152 ms` | `DRIFT_BREACH` |
| `d0500` (500 ms headline) | `+116.546 mm` (PASS) | `-93.227 mm` (FAIL) | `280.9 mm` | `52.88 ms*s` | `162 ms` | `DRIFT_BREACH` |
| `d0500` separate repair | `+116.546 mm` (PASS) | `0.0 m` diff vs ref | `0.0 mm` | `0.00 ms*s` | `14 ms` snap | Verified (`<= 1e-8`) |
| `d0580` (580 ms) | `+5.102 mm` (PASS) | `-394.407 mm` (FAIL) | `541.3 mm` | `71.36 ms*s` | `182 ms` | `DRIFT_BREACH` |
| `d0600` (600 ms) | `-42.528 mm` (FAIL) | `-479.838 mm` (FAIL) | `607.2 mm` | `76.32 ms*s` | `194 ms` | `BOTH_FAIL_DRIFT` |

Key findings from the 66-pair Monte Carlo sweep (51 exhaustive 10 ms grid points from 0 to 500 ms plus 15 coarser 20 ms points from 520 to 800 ms, 140 native branches total):

- Stored-reference drift (`>= 10 mm` Euclidean separation from the paired latest-pending reference) flags silent trajectory erosion at 170 ms, 300 ms earlier across the parameter sweep than the 470 ms hard wall breach. Inside the 500 ms incident, the 10 mm alarm fires at `4.372 s`, 610 ms before wall contact.
- Closed-loop Directional SNR (`dSNR`), adapted from real-time closed-loop neural-decoder quadcopter control (Willsey et al., Nature Medicine 31, Jan 2025, `doi:10.1038/s41591-024-03341-8`), decomposes each applied guidance vector into parallel stabilizing signal vs orthogonal and anti-phase error. During the post-recovery drain window (`4.20` to `4.42 s`), FIFO's `dSNR` drops 8.6x relative to latest-pending (`0.15` vs `1.32`), with 73.0% of ticks phase-reversed.
- 1 ms time-step refinements (`dt = 1000 us`) on `d0000`, `d0460`, `d0470`, and `d0500` preserve all classifications and exact discrete scheduler event lineage, with clearance agreement within `0.0014 mm`.

## Aleph Hardware Bench, Temporal Neural Estimator, and Elodin Foundry

To test whether the same recovery-window mechanics hold with a learned estimator in the loop and to evaluate quantization and control-law fixes, `margin/aleph_bench.py` and `margin/foundry_audit.py` run 8 additional native Elodin `v0.22.0` closed-loop scenarios (stored portably in `cases/aleph_foundry_bench.json`):

- Temporal neural estimator (`margin/aleph_bench.py`): A 4-layer zero-bias temporal network (`TemporalConv(3x4->16) -> FC(48) -> FC(48) -> Linear(2, bias=False)`, 3,360 parameters, 60 ms temporal window) trained in JAX (`val R^2 = 0.9996`, `0.000 m/s^2` zero-state bias). Symmetric per-channel `INT8` quantization reduces weight storage by `3.52x` (`13,440 B` to `3,816 B`) at `47.81 dB` mean SQNR, holding `0.61 mm` closed-loop RMS position parity against FP32 on native Elodin.
- Silent decoder drift vs online zero-mean recalibration: Injecting `-0.42 m/s^2` of uncalibrated lateral bias drift into a 450 ms `INT8 + FIFO` flight turns a passing stall duration into a `-24.32 mm` corridor breach (`drain dSNR = 0.44`). Adding online zero-mean bias tracking (ReFIT-style) with latest-pending recovers `+129.85 mm` clearance (`drain dSNR = 1.49`, `4.5%` phase reversal).
- Static sensor-isolation proof (`margin/aleph_world.py`): Audited with Elodin Foundry's AST Auto-Ontology compiler across 4 decoupled ECS systems (`orin_neural_estimator_guard -> stm32_attitude_mixer -> apply_rotor_wrench | aero_gravity_drag_env`), verifying `strict_estimate_only = True` with 0 ground-truth reads by estimator or controller systems.
- Evolutionary fault discovery and controller synthesis (`margin/foundry_audit.py`): Using Elodin Foundry's seeded LHS and shrink-box evolutionary optimizer, a 36-trial adversarial search over pause onset, duration, and gust peak located a peak regression ridge at onset `3.79 s`, `530 ms` stall, `2.834 m/s^2` gust (`+16.22 mm` latest vs `-272.44 mm` FIFO, `288.66 mm` loss). A second 36-trial synthesis search tuned a causal dual-clock age-compensated controller that raises 500 ms FIFO clearance from `-93.23 mm` (FAIL) to `+208.13 mm` (PASS) while keeping nominal 0 ms flight at `+210.51 mm` (PASS). Both native Elodin DB exports pass 5/5 independent parquet checks via Foundry's verifier (`finiteness`, `min_ticks`, `quat_norm_tol = 1.11e-16`, `altitude_corridor_bound`, `lateral_corridor_bound`).

## Native Elodin Editor Streaming and Static Web Workbench

- Live `db-client` streaming (`margin/replay.py`, `schematic.py`): `margin replay --live` streams canonical poses, corridor clearance, `drift.pos_m`, `drift.clearance_loss_m`, `cand.queue_depth` (19 components total), and 8 severity-tagged `margin.event` alerts tick-by-tick into a live Elodin Editor over `elodin.db.TableWriter`. Archive mode compacts the comparison DB via `elodin-db compact` to `2.48 MiB` with `0.0` pose and clearance readback error.
- Offline 3D investigation report (`report/`): A zero-CDN HTML/CSS/ES-module workbench with vendored MIT Three.js `r172`, compact columnar `plots_fast/` payloads (`~37 KB` gzipped per case, `14.3 MiB` total static deploy), synchronized clearance/drift/age SVG telemetry, causal command-lineage lookup, the Aleph/Foundry benchmark view, and an interactive Live Lab (explicitly marked as a client-side 500 Hz RK4 mirror, separate from recorded native Elodin DB evidence).

## Quickstart

Requires Python 3.13, [`uv`](https://docs.astral.sh/uv/), and pinned official Elodin `v0.22.0` (`elodin` and `elodin-db` on `PATH` or under `.tools/bin/`; see [`docs/runtime.md`](docs/runtime.md)).

```bash
# Sync the locked Python 3.13 + elodin==0.22.0 environment
uv sync --locked

# Run the full test suite (75 tests)
uv run python -m pytest -q

# Run the portable frozen CI regression gate (exit 0 = matched)
uv run margin verify cases/recovery-window.json --out out/verify

# Run a single pause duration (reference, FIFO candidate, and distinct repaired-latest)
uv run margin run --duration-ms 500 --out out/incident

# Execute the full 66-pair native Monte Carlo scan, 1 ms refinements, and minimum witness
uv run margin scan --out out/scan

# Export and serve the offline 3D workbench on 127.0.0.1
uv run margin report out/scan --serve

# Stream a flight live into Elodin Editor via db-client (TableWriter)
uv run margin replay out/scan --duration-ms 500 --live --start-s 2.8

# Or open the compacted comparison DB archive in native Elodin Editor
uv run margin replay out/scan --duration-ms 500
```

## Repository Layout

```text
margin/
  model.py         Frozen hover_yz_roll_v2 constants and native Elodin Body/six_dof(Rk4) world
  aleph_world.py   Sensor-isolated 4-system Aleph STM32H7 / Orin NX Elodin ECS world
  aleph_bench.py   JAX 4-layer temporal neural estimator (FP32 vs per-channel INT8) and native runner
  foundry_audit.py Elodin Foundry ontology, evolutionary optimizer, and parquet verifier driver
  timing.py        Tick-exact single observation worker (FIFO cap 64 vs latest-pending)
  run.py           Shared evaluate_case, guidance/attitude loops, atomic evidence, margin verify
  analysis.py      Evidence validator, SHA-256 checks, stored-ref drift, AoI excess, dSNR, minimum witness
  campaign.py      Immutable 66-pair plan builder, native `elodin monte-carlo run`, result collector
  replay.py        Comparison DB exporter, pre/post-compact verifier, live db-client Editor streamer
  report.py        Static report exporter (`plots/` + compact `plots_fast/`), Pages bundler, loopback server
  cli.py           Five-command CLI (`run`, `scan`, `report`, `replay [--live]`, `verify`)
sim_entry.py       Native Monte Carlo entrypoint (ELODIN_MONTE_CARLO_PLANNING=1 safe)
hooks/score.py     Native `post_run(ctx)` scoring hook
schematic.py       Native Elodin v0.22.0 `elodin.ui.Schematic` with corridor, drift, queue, and alert views
report/            Offline 3D Three.js workbench (`index.html`, `style.css`, `app.js`, `scene3d.js`, `aleph_ui.js`, `lab.js`)
cases/
  recovery-window.json     Portable frozen regression case
  aleph_foundry_bench.json Portable Aleph neural + Elodin Foundry verification artifacts
contracts/         Normative v2 JSON schemas, field dictionary, and 66-pair grid definition
tests/             75 unit, native-probe, physics, drift, dSNR, Aleph/Foundry, UI, and release tests
docs/              Model, runtime pin, evidence contract, measured results, and upstream attribution
```

## Documentation

- [`docs/model.md`](docs/model.md): Physical model, ENU frame, quaternion/effector equations, and timing assumptions
- [`docs/runtime.md`](docs/runtime.md): Elodin `v0.22.0` runtime pin, asset SHA-256 digests, and verified native callback behavior
- [`docs/evidence.md`](docs/evidence.md): Evidence validation, SHA-256 integrity checks, corruption handling, and DB readback
- [`docs/results.md`](docs/results.md): Full measured tables, 1 ms refinements, DB compaction sizes, and report payload budgets
- [`docs/attribution.md`](docs/attribution.md): Upstream Elodin Systems attribution and project boundary

## Attribution and Scope

Unmodified official Elodin `v0.22.0` provides the rigid-body `Body`/`six_dof(Rk4)` physics engine, Cranelift compilation, native Monte Carlo campaign runner and hooks, TelemetryDB storage and compaction, `elodin.db.TableWriter` streaming, and native 3D Editor. MARGIN is an independent project built on top of those primitives; see [`docs/attribution.md`](docs/attribution.md) for details.
