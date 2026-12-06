# Upstream Attribution & Project Boundary

## Upstream Elodin Capabilities Credited

**MARGIN: Recovery Window** is an independent open-source project built on top of unmodified official **Elodin `v0.22.0`** (release commit `8fd736a923e5697ba86418220bebf1914a26f9ed`, [github.com/elodin-sys/elodin](https://github.com/elodin-sys/elodin)).

We explicitly credit Elodin Systems for the core infrastructure this project uses and builds beside:

| Upstream Facility | Source Reference (`v0.22.0`) | How MARGIN Uses / Credits It |
|---|---|---|
| **Rigid-Body Simulation & Integrator** | `el.Body`, `el.six_dof`, `el.Integrator.Rk4`, `cranelift` backend | Performs all production 6-DOF rigid-body physics integration (`margin/model.py`); MARGIN does not substitute an external integrator. |
| **Native Monte Carlo Campaigns** | [`examples/monte-carlo`](https://github.com/elodin-sys/elodin/tree/main/examples/monte-carlo) | Supplies plan materialization, worker slots, process lifecycle, named `post_run(ctx)` scoring hooks, and `keep_run_db` retention (`margin/campaign.py`, `sim_entry.py`, `hooks/score.py`). |
| **Standalone DB Client & Native Schematic** | [`examples/db-client`](https://github.com/elodin-sys/elodin/tree/main/examples/db-client), `elodin.db`, `elodin.ui` | Supplies embedded DB export (`Server`, `Client`, `TableWriter`, `time_series`), compaction (`elodin-db compact`), and read-only native Editor review (`margin/replay.py`, `schematic.py`). |
| **Native Determinism & Witness Tooling** | [`examples/many-agents`](https://github.com/elodin-sys/elodin/tree/main/examples/many-agents), `elodin determinism` | Elodin already ships prepared handles, ordered `pre_commit` hooks, deterministic witnesses, first-mismatch comparison, and hook replay. MARGIN credits these native facilities rather than claiming to invent replay or falsification. |
| **Multirate Force Patterns** | [`examples/drone`](https://github.com/elodin-sys/elodin/tree/main/examples/drone) | Informed the native `q @ SpatialForce` effector pattern without importing the full coupled drone estimator application. |

## What MARGIN Adds

MARGIN isolates one concrete flight-software and systems-integration engineering decision:
- Two observation-worker queue policies (**FIFO** vs **latest-pending**) can report an identical **`520 ms`** peak observation age while diverging by **`209.8 mm`** in physical clearance after worker recovery.
- MARGIN records exact observation-to-guidance-to-attitude causal lineage, exhaustively scans a declared finite `10 ms` pause-duration grid (`0..500 ms` + coarser `520..800 ms`) without assuming monotonicity, confirms the smallest tested failing witness (`470 ms`) with `1 ms` step refinements, verifies a separately rerun policy repair (`0.0 m` repeatability diff), exports a readback-verified native comparison DB for Elodin Editor, and freezes a portable CLI regression case (`cases/recovery-window.json`).

## Independent Project Notice

This repository is an independent technical project built for the Elodin ecosystem. It requires no physical Aleph hardware, GPU, or external API service (the lightweight JAX temporal neural estimator trains locally on CPU in ~2 seconds), and makes no claim of official affiliation or endorsement by Elodin Systems, Inc.
