"""Elodin v0.22.0 native Editor schematic for MARGIN: Recovery Window comparison DBs.

Defines `build() -> elodin.ui.Schematic` for both read-only archive inspection:
    elodin editor --read-only --schematic schematic.py <comparison_db_dir>
and live `db-client` streaming:
    elodin editor --schematic schematic.py 127.0.0.1:<port>

Frames the Y-Z corridor cross-section with both vehicles (`ref` mint, `cand` coral),
their 3D trajectory trails, +/-0.75 m corridor boundary planes and +/-0.57 m center-limit
markers, synced clearance/source-age/stored-reference-drift/queue-backlog graphs, and the
live recovery & drift event stream.
"""

from __future__ import annotations

import elodin.ui as ui

# Flight-test instrument palette matching MARGIN specification
MINT_REF = ui.color(56, 217, 169)
CORAL_CAND = ui.color(255, 107, 107)
AMBER_WALL = ui.color(245, 158, 11, 145)
AMBER_DRIFT = ui.color(245, 158, 11)
SLATE_LIMIT = ui.color(148, 163, 184, 95)
INDIGO_QUEUE = ui.color(155, 140, 255)


def build() -> ui.Schematic:
    """Build the native Elodin v0.22.0 comparison & live-drift schematic."""
    return ui.schematic(
        ui.hsplit(
            ui.viewport(
                name="Y-Z Corridor Cross-Section",
                fov=42.0,
                pos="(0,0,0,1,3.4,0.0,2.0)",
                look_at="(0,0,0,1,0.0,0.0,2.0)",
                show_grid=True,
                show_arrows=True,
                active=True,
                share=0.55,
            ),
            ui.vsplit(
                ui.graph(
                    "ref.clearance_m, cand.clearance_m",
                    name="Clearance Margin (m)",
                    colors=[MINT_REF, CORAL_CAND],
                    share=0.28,
                ),
                ui.graph(
                    "ref.source_age_ms, cand.source_age_ms",
                    name="Applied Source Age (ms)",
                    colors=[MINT_REF, CORAL_CAND],
                    share=0.28,
                ),
                ui.tabs(
                    ui.graph(
                        "drift.pos_m, drift.clearance_loss_m",
                        name="Stored-Ref Drift (m)",
                        colors=[AMBER_DRIFT, CORAL_CAND],
                    ),
                    ui.graph(
                        "ref.y_m, cand.y_m",
                        name="Lateral Position y (m)",
                        colors=[MINT_REF, CORAL_CAND],
                    ),
                    ui.graph(
                        "cand.queue_depth",
                        name="FIFO Queue Backlog",
                        colors=[INDIGO_QUEUE],
                    ),
                    share=0.26,
                ),
                ui.log_stream(
                    "margin.event",
                    name="Recovery & Drift Events",
                    share=0.18,
                ),
                share=0.45,
            ),
        ),
        # Vehicle rigid-body footprints: 0.36 m lateral span = 2 * 0.18 m exclusion radius
        # Note: Elodin ui.box uses Bevy mesh axes (x=depth, y=vertical, z=lateral in ENU)
        ui.object_3d(
            "ref.world_pos",
            ui.box(x=0.22, y=0.05, z=0.36, color=MINT_REF),
        ),
        ui.object_3d(
            "cand.world_pos",
            ui.box(x=0.22, y=0.05, z=0.36, color=CORAL_CAND),
        ),
        # Vehicle trajectory trails
        ui.line_3d("ref.world_pos", line_width=2.5, color=MINT_REF),
        ui.line_3d("cand.world_pos", line_width=2.5, color=CORAL_CAND),
        # Declared +/-0.75 m corridor boundary walls (vertical planes spanning z in [0.5, 3.0] m)
        ui.object_3d(
            "corridor.wall_plus_pos",
            ui.box(x=0.50, y=2.50, z=0.014, color=AMBER_WALL),
        ),
        ui.object_3d(
            "corridor.wall_minus_pos",
            ui.box(x=0.50, y=2.50, z=0.014, color=AMBER_WALL),
        ),
        # Declared +/-0.57 m center-excursion limit markers (0.75 - 0.18 m)
        ui.object_3d(
            "corridor.limit_plus_pos",
            ui.box(x=0.16, y=2.50, z=0.008, color=SLATE_LIMIT),
        ),
        ui.object_3d(
            "corridor.limit_minus_pos",
            ui.box(x=0.16, y=2.50, z=0.008, color=SLATE_LIMIT),
        ),
        coordinate=ui.coordinate("ENU"),
        theme=ui.theme(mode="dark"),
    )


if __name__ == "__main__":
    print(build().emit_kdl(), end="")
