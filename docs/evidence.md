# Evidence, Validation, Scoring, and Native Replay Contract

This document summarizes the authoritative on-disk evidence pipeline for **MARGIN: Recovery Window v2.0** on official Elodin `v0.22.0` (`8fd736a923e5697ba86418220bebf1914a26f9ed`, `cranelift` backend).

## 1. Per-Run Evidence Layout & Atomic Finalization

Every executed branch writes application evidence under `<run_root>/margin/`, completely separated from native Elodin Monte Carlo artifacts (`db/`, `metrics.json`, `result.json`, `context.json`, `sim_summary.json`, `post_run_result.json`). Native retention (`keep_run_db = "never"`) may remove `<run_root>/db/` without deleting `<run_root>/margin/`.

| Artifact | Role | Integrity Rule |
| --- | --- | --- |
| `margin/case.json` | Frozen `margin.recovery.case.v2` input & resolved model constants | Written atomically (`tmp` + `fsync` + `os.replace`), raw-byte SHA-256 hashed |
| `margin/trace.csv` | Exact `N + 1` canonical rows (`6001` at `dt=2000 us`, `12001` at `dt=1000 us`) in full float64 precision | Written atomically, raw-byte SHA-256 hashed |
| `margin/events.jsonl` | Ordered discrete event stream (`capture`, `replace`, `start`, `ready`, `guidance`, `command`) | Written atomically, raw-byte SHA-256 hashed |
| `margin/summary.json` | `margin.recovery.summary.v2` completion marker, SHA-256 digests, source/environment identity, counts, requirements, metrics | Written **last** atomically; `complete=true` only after full on-disk validation succeeds |

All authoritative validation and scoring live in a single source of truth: [`margin/analysis.py`](../margin/analysis.py). `margin/run.py` delegates post-write scoring directly to `validate_and_score_run_dir(..., check_hashes=False)`, and all downstream consumers (`hooks/score.py`, `classify_pair`, `check_repeatability`, `margin replay`, `margin scan`) re-validate from disk with `check_hashes=True`.

## 2. Valid Physical Failure vs. `INVALID` Evidence

- **Finite physical violation** (for example, the 500 ms FIFO candidate reaching `y = -0.663 m`, `clearance = -93.227 mm`, or crossing beyond `|y| = 0.75 m` with consistent finite state and valid lineage) remains **`valid=true`, `complete=true`, `overall="FAIL"`, `pass=false`**.
- **Any structural, integrity, or contract violation** produces **`valid=false`, `complete=false`, `overall="INVALID"`, `pass=false`, `requirements=null`, `metrics=null`** with a concise non-empty `error` string:
  - Missing `margin/summary.json` (interrupted process) or pre-recorded callback error (`complete=false`).
  - Raw-byte SHA-256 digest mismatch for `case.json`, `trace.csv`, or `events.jsonl`, or tampered `summary.json` contradicting recomputed counts/margins/verdicts.
  - Non-finite JSON constants (`NaN`, `Infinity`, `-Infinity`) or non-finite CSV fields.
  - Wrong canonical row count or step/`t_us` mismatch (`t_us != step * physics_dt_us`).
  - Quaternion normalization error `|norm(q) - 1| > 1e-8`, derived `roll_rad` drift `> 1e-9`, off-axis planar symmetry violation `max(|x|, |vx|, |qy|, |qz|, |wy|, |wz|) > 1e-9`, or `clearance_m` mismatch vs `0.57 - |y_m| > 1e-12`.
  - Event stream corruption: non-consecutive `event_seq`, non-monotonic `t_us`, intra-tick boundary order violation (`ready < capture < replace < start < guidance < command`), capture `[y, z]`/`[vy, vz]` deviating `> 1e-12` from the branch's own canonical `trace.csv` row, `start` during pause `[onset, onset + duration)`, `ready` without exact accumulated unpaused service `== 6000 us`, non-increasing `ready` IDs, replaced observation starting/finishing/consumed, unknown source ID, or ending-interval `applied_command_id != ((idx - 1) * dt_us) // 4000`.

## 3. Physical Requirements, Pair Classification & Minimum Witness

| Requirement | Margin Formula | Guard | Pass / Fail Rule |
| --- | --- | --- | --- |
| `clearance` | `min_t(0.57 - \|y(t)\|)` | `0.002 m` | `> +guard` PASS, `< -guard` FAIL, else INCONCLUSIVE |
| `altitude` | `min_t(z(t) - 0.5, 3.0 - z(t))` | `0.002 m` | `> +guard` PASS, `< -guard` FAIL, else INCONCLUSIVE |
| `tilt` | `radians(35) - max_t(\|roll(t)\|)` | `0.002 rad` | `> +guard` PASS, `< -guard` FAIL, else INCONCLUSIVE |
| `recovery_position` | `0.10 - max_[10s,12s] hypot(y, z - 2)` | `0.002 m` | `> +guard` PASS, `< -guard` FAIL, else INCONCLUSIVE |
| `recovery_speed` | `0.10 - max_[10s,12s] hypot(vy, vz)` | `0.002 m/s` | `> +guard` PASS, `< -guard` FAIL, else INCONCLUSIVE |

- **Pair classification (`classify_pair`)** enforces full case/source/environment compatibility first (`INCOMPARABLE` on mismatch), branch validity second (`INVALID` on missing/corrupt branch), and then assigns the exact 8-label contract (`BOTH_PASS`, `CLEARANCE_REGRESSION`, `OTHER_REGRESSION`, `BOTH_FAIL`, `REFERENCE_ONLY_FAIL`, `INCONCLUSIVE`, `INVALID`, `INCOMPARABLE`).
- **Repair repeatability (`check_repeatability`)** verifies a distinct `role="repair"`, `policy="latest"` run agrees with `reference` across all canonical rows within `<= 1e-8 m` (position), `<= 1e-8 m/s` (velocity), and `<= 1e-8 rad` (roll).
- **Step-size lineage invariance (`check_event_lineage_invariance`)** verifies identical discrete `(event_seq, t_us, kind, IDs)` event streams across `dt=2000 us` and `dt=1000 us`.
- **Minimum witness (`compute_minimum_witness`)** exhaustively inspects every 10 ms grid point in `0..500 ms` at fixed onset `3.70 s` without assuming monotonicity or binary-searching; reports `CONFIRMED` only when an eligible `CLEARANCE_REGRESSION` exists and every shorter grid point is valid, compatible, and conclusively falsifies the predicate (`candidate.requirements.clearance.verdict == "PASS"` or `reference.overall == "FAIL"`).

## 4. Native Monte Carlo Entrypoint & Score Hook

- [`sim_entry.py`](../sim_entry.py): Thin native campaign entrypoint with zero duplicated physics or scoring logic.
  - Detects planning/introspection mode (`ELODIN_MONTE_CARLO_PLANNING=1` or argv `plan` / `params` / `components`) **before** touching `el.monte_carlo.params().meta`, builds the nominal hover world via `build_hover_world(2000)`, emits the native recipe, and returns without writing `margin/` evidence or calling `el.monte_carlo.result()`.
  - In execution mode, validates `meta["case_file"]`, runs `evaluate_case(..., managed_by_mc=True)`, and emits finite scalar results via `el.monte_carlo.result(...)`.
- [`hooks/score.py`](../hooks/score.py): Implements `post_run(ctx)` by calling `validate_and_score_run_dir(Path(ctx.run_dir), check_hashes=True)` and returning explicit booleans (`valid`, `pass`) plus scalar margins (`clearance_m`, `altitude_margin_m`, `tilt_margin_rad`, `recovery_position_margin_m`, `recovery_speed_margin_mps`, `max_guidance_age_us`). Never writes `metrics.json` directly, and always returns `{"valid": False, "pass": False}` on missing or corrupt evidence.

## 5. Native Comparison DB & Read-Only Elodin Editor Replay

`uv run margin replay <source_dir> --duration-ms <ms> [--no-editor]` builds a standalone compacted comparison DB (`<source_dir>/replay/d<ms>`) through a four-stage subprocess pipeline in [`margin/replay.py`](../margin/replay.py):

1. **Export subprocess (`--_export-worker`)**: Starts an embedded `elodin.db.Server`, writes canonical timestamps `0, dt_us, ..., 12_000_000` with blocking `TableWriter.write(...)` for `ref.*`, `cand.*` (and `repair.*` when present): `world_pos` (`f64[7]` labeled `qx,qy,qz,qw,x,y,z`), `clearance_m`, `y_m`, `source_age_ms`, `applied_obs_id` (`i64`), plus static corridor boundary markers (`corridor.wall_{plus,minus}_pos`, `corridor.limit_{plus,minus}_pos`) and sorted milestone messages on `margin.event` (starting at `t_us=0` so `earliest_timestamp() == 0`). Waits for server ingest drain before stopping cleanly.
2. **Pre-compact readback subprocess (`--_verify-worker`)**: Reopens the persisted DB in a fresh process, verifies `earliest_timestamp() == 0`, exact row counts, exact canonical timestamps, finite payloads matching `trace.csv` to `<= 1e-12`, **independently recomputes `0.57 - |y|` directly from persisted DB `world_pos[:, 5]`**, and verifies all `margin.event` messages.
3. **Compaction**: Runs `elodin-db compact <db_dir>` only after all writers and readers have exited (reclaiming ~328 GiB sparse preallocation down to `~2.20 MiB` apparent / `~2.44 MiB` allocated on the 500 ms trio).
4. **Post-compact readback subprocess (`--_verify-worker`)**: Reopens the compacted DB in a second fresh process and re-verifies every timestamp, pose, scalar, independent clearance, and event message before atomically placing the DB and receipt.

Opening in read-only Elodin Editor uses an argv array (never a shell string) with [`schematic.py`](../schematic.py):

```bash
uv run margin replay out/incident --duration-ms 500
```
