# Measured Native Release Results

All numbers in this document are measured directly from the clean-commit native Elodin `v0.22.0+8fd736a` release run (`out/scan_release`), executed on commit **`fdc6799069c0a246870f81e269a014ade179970d`** (`dirty: false`, upstream Elodin commit `8fd736a923e5697ba86418220bebf1914a26f9ed`, Python `3.13.13`, macOS `Darwin-27.2.0` `arm64`, `cranelift` backend, `RK4`, `evidence_mode = modeled_timing`).

---

## 1. Headline 500 ms Incident (`d0500`, Pause `[3.70, 4.20) s`)

| Monitor / Metric | Guard | Reference (`latest`) | Candidate (`fifo`) | Separate Repair (`latest`) |
|---|---|---:|---:|---:|
| **Overall Verdict** | — | **`PASS`** | **`FAIL`** (valid physical fail) | **`PASS`** |
| **Clearance margin** (`min(0.57 - |y|)`) | `±2.0 mm` | **`+116.546 mm`** (`PASS`, at `4.010 s`) | **`-93.227 mm`** (`FAIL`, at `5.214 s`) | **`+116.546 mm`** (`PASS`, at `4.010 s`) |
| **Altitude margin** (`min(z-0.5, 3.0-z)`) | `±2.0 mm` | `+969.647 mm` (`PASS`) | `+967.513 mm` (`PASS`) | `+969.647 mm` (`PASS`) |
| **Roll tilt margin** (`35° - max(|phi|)`) | `±0.002 rad` | `+0.270311 rad` (`PASS`) | `+0.258316 rad` (`PASS`) | `+0.270311 rad` (`PASS`) |
| **Recovery position `[10, 12] s`** | `±2.0 mm` | `+81.209 mm` (`PASS`) | `+62.641 mm` (`PASS`) | `+81.209 mm` (`PASS`) |
| **Recovery speed `[10, 12] s`** | `±0.002 m/s` | `+0.027090 m/s` (`PASS`) | `+0.003696 m/s` (`PASS`) | `+0.027090 m/s` (`PASS`) |
| **Peak guidance observation age** | — | **`520 ms`** (`520,000 us`) | **`520 ms`** (`520,000 us`) | **`520 ms`** (`520,000 us`) |
| **First clearance crossing** | `0.0 m` | `None` | **`4.982 s`** (`4,982,000 us`) | `None` |
| **Applied source at worst excursion** | — | `obs #184` (`330 ms` old at `4.010 s`) | **`obs #260` (`14 ms` old at `5.214 s`)** | `obs #184` (`330 ms` old at `4.010 s`) |
| **Actuator saturation observed** | — | `false` | `false` | `false` |
| **Worker counts** (`cap / start / ready / repl`) | — | `600 / 575 / 575 / 25` | `600 / 600 / 600 / 0` | `600 / 575 / 575 / 25` |

- **Pair classification**: `CLEARANCE_REGRESSION` (`209.772 mm` clearance swing under identical `520 ms` peak guidance age).
- **Separate repair repeatability** (`d0500-repair-h2000-a00` vs `d0500-reference-h2000-a00` across all `6,001` canonical rows): `max_pos_diff = 0.0 m`, `max_vel_diff = 0.0 m/s`, `max_roll_diff = 0.0 rad` (tolerance `<= 1e-8`). Distinct `run_id` and `case_sha256`, bit-identical `trace_sha256` (`61432171c7a947e2...`) and `events_sha256` (`62a7a03f8f1fce7e...`).

---

## 2. Bounded 66-Pair Native Monte Carlo Scan (`out/scan_release`)

Executed via official `elodin monte-carlo run sim_entry.py` (`workers = 2`, `retries = 0`, `timeout = 30s`, `keep_run_db = "never"`, `hooks/score.py` post-run scoring):

- **Total native branches executed**: **`140`** (`66` pairs / `132` sweep branches + `1` distinct 500 ms repair + `5` required `1 ms` refinements + `2` auto-triggered `460 ms` shorter-neighbor `1 ms` refinements; `0` reused; `132/132` score hooks verified; `0` uncompacted `db/` directories retained).
- **Outcome distribution across all 66 pairs**:
  - **`BOTH_PASS`**: **47 pairs** (`d0000` through `d0460`, `0..460 ms` at `10 ms` resolution)
  - **`CLEARANCE_REGRESSION`**: **8 pairs** (`d0470`, `d0480`, `d0490`, `d0500` on `10 ms` grid; `d0520`, `d0540`, `d0560`, `d0580` on `20 ms` coarse grid)
  - **`BOTH_FAIL`**: **11 pairs** (`d0600` through `d0800`, `20 ms` coarse grid — confirming that queue policy alone cannot rescue unbounded outage durations)
- **Confirmed minimum witness (`G11`)**:
  - Status: **`CONFIRMED`** (`unresolved_duration_us = []`)
  - Exact claim: **`470 ms (smallest tested duration on the 10 ms grid at onset 3.70 s, within 0..500 ms)`**
  - Boundary contrast:
    - Shorter neighbor `d0460` (`460 ms`): `BOTH_PASS` — reference `+116.546 mm`, FIFO `+23.433 mm`
    - Confirmed witness `d0470` (`470 ms`): `CLEARANCE_REGRESSION` — reference `+116.546 mm`, FIFO `-3.972 mm`
    - Upper transition `d0580` → `d0600`: reference shifts from `+5.102 mm` (`PASS`) to `-42.528 mm` (`FAIL`), moving from `CLEARANCE_REGRESSION` to `BOTH_FAIL`.
- **Cross-check vs independent nonlinear planar calculation**: Across all 66 native pairs (`0..800 ms`), maximum native-vs-reference difference is **`2.330e-12 m`** (`ref`) and **`1.628e-12 m`** (`cand`) at `d0800`.

---

## 3. Physics Step Refinements (`dt = 1000 us`, 12,001 Canonical Rows)

All four refined cases preserve classification, pass every guard bound (`<< 1 mm` clearance tolerance), and maintain bit-identical discrete event lineage across `2 ms` and `1 ms`:

| Case | Classification (`2 ms → 1 ms`) | Ref Clearance Diff | Cand Clearance Diff | Max Guard Ratio | Lineage Invariant |
|---|---|---:|---:|---:|---|
| **Nominal (`d0000`)** | `PASS → PASS` | `0.000117 mm` | — | `0.000401` | `True` |
| **Headline (`d0500`)** | `CLEARANCE_REGRESSION → CLEARANCE_REGRESSION` | `0.001204 mm` | `0.000276 mm` | `0.000671` | `True` |
| **Minimum (`d0470`)** | `CLEARANCE_REGRESSION → CLEARANCE_REGRESSION` | `0.001204 mm` | `0.000414 mm` | `0.001136` | `True` |
| **Neighbor (`d0460`, near-guard)** | `BOTH_PASS → BOTH_PASS` | `0.001204 mm` | `0.001377 mm` | `0.000756` | `True` |

---

## 4. Native Comparison DB & Offline Investigation Report Budgets

- **Comparison DB (`d0500`)**:
  - `6,001` canonical timestamps (`0, 2000, ..., 12,000,000 us`), `6` milestone messages on `margin.event`, `earliest_timestamp() == 0`.
  - Pre-compact and post-compact fresh subprocess readback: `0.00e+00` error across `world_pos`, `clearance_m`, `y_m`, `source_age_ms`, `applied_obs_id`, and independently recomputed `0.57 - |world_pos[:, 5]|` for `ref`, `cand`, and `repair`.
  - `elodin-db compact`: `335,872.0 MiB` sparse apparent → **`2.20 MiB`** apparent (`2.44 MiB` allocated on disk).
  - Reopened cleanly in read-only native Elodin `v0.22.0` Editor on Apple M5 Pro Metal (`121.3 FPS`, `TPS 500.0`, all 16 schematic components active).
- **Offline Investigation Report (`out/scan_release/report/`)**:
  - Initial UI assets (`index.html` + `style.css` + `app.js` + `index.json` + `meta.json`): **`185.42 KiB`** (budget `< 300 KiB`).
  - Typical pair plot JSON (`d0500.json`): **`763.14 KiB`**; maximum across all 66 pairs: **`771.25 KiB`** (budget `< 1 MiB`); repair plot (`d0500_repair.json`): **`380.49 KiB`**.
  - Full-data extrema survival through lossless 100 Hz export: `0.0` error on every pair.
