"""Native Elodin v0.22.0 two-step probe, exception cancellation, and runtime guards."""

import json
import os
import shutil
import sys
import time
from pathlib import Path

import elodin as el
import jax.numpy as jnp
import numpy as np
import pytest

from margin.runtime import (
    REPO_ROOT,
    IncompatibleRuntimeError,
    allocate_port_block,
    collect_environment,
    ensure_cranelift_backend,
    write_environment_json,
)

ExtCtrl = el.Annotated[
    el.jax.Array,
    el.Component("ext_ctrl", el.ComponentType(el.PrimitiveType.F64, (2,))),
]
GustAcc = el.Annotated[
    el.jax.Array,
    el.Component("gust_acc", el.ComponentType(el.PrimitiveType.F64, (1,))),
]


@el.dataclass
class ProbeVehicle(el.Archetype):
    ext_ctrl: ExtCtrl
    gust_acc: GustAcc


@el.map
def probe_effector(
    pos: el.WorldPos,
    vel: el.WorldVel,
    ctrl: ExtCtrl,
    gust: GustAcc,
    force: el.Force,
) -> el.Force:
    q = pos.angular()
    body_wrench = el.SpatialForce(
        torque=jnp.array([ctrl[1], 0.0, 0.0]),
        linear=jnp.array([0.0, 0.0, ctrl[0]]),
    )
    rot_wrench = q @ body_wrench
    world_linear = (
        rot_wrench.linear()
        + jnp.array([0.0, 1.2 * gust[0], -1.2 * 9.81])
        - 0.18 * vel.linear()
    )
    return force + el.SpatialForce(torque=rot_wrench.torque(), linear=world_linear)


def _build_probe_world() -> tuple[el.World, el.System]:
    w = el.World()
    w.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(linear=np.array([0.0, 0.0, 2.0])),
                world_vel=el.SpatialMotion(),
                inertia=el.SpatialInertia(mass=1.2, inertia=np.array([0.02, 0.02, 0.04])),
            ),
            ProbeVehicle(
                ext_ctrl=np.array([1.2 * 9.81, 0.0], dtype=np.float64),
                gust_acc=np.array([0.0], dtype=np.float64),
            ),
        ],
        name="drone",
    )
    sys_ = el.six_dof(time_step=0.002, sys=probe_effector, integrator=el.Integrator.Rk4)
    return w, sys_


def _run_world_native(world: el.World, system: el.System, **kwargs) -> None:
    prev_argv = list(sys.argv)
    prev_path = os.environ.get("PATH", "")
    tools_bin = str((REPO_ROOT / ".tools" / "bin").resolve())
    port = allocate_port_block(4)
    try:
        sys.argv = ["margin-probe", "run", f"127.0.0.1:{port}"]
        if tools_bin not in prev_path.split(os.pathsep):
            os.environ["PATH"] = f"{tools_bin}{os.pathsep}{prev_path}"
        world.run(system, **kwargs)
    finally:
        sys.argv = prev_argv
        os.environ["PATH"] = prev_path


def test_backend_guard_rejects_unexpected_override() -> None:
    assert ensure_cranelift_backend({}) == "cranelift"
    assert ensure_cranelift_backend({"ELODIN_BACKEND": "cranelift"}) == "cranelift"
    with pytest.raises(IncompatibleRuntimeError, match="cranelift"):
        ensure_cranelift_backend({"ELODIN_BACKEND": "jax-cpu"})


def test_pinned_v022_environment_record() -> None:
    env = collect_environment(REPO_ROOT, strict_pin=True)
    assert env["backend"] == "cranelift"
    assert env["sdk"].startswith("0.22.0")
    assert "0.22.0" in env["cli"]
    assert "0.22.0" in env["db"]
    assert len(env["lock_sha256"]) == 64
    out = write_environment_json(REPO_ROOT / "environment.json", REPO_ROOT)
    assert out.is_file()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["elodin_release"] == "0.22.0"


def test_two_step_native_body_probe_canonical_rows_and_order() -> None:
    dt_us = 2000
    out_dir = REPO_ROOT / "out" / "probe" / "two_step"
    db_dir = out_dir / "db"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    w, sys_ = _build_probe_world()
    callback_order: list[tuple[str, int]] = []
    pre_positions: list[np.ndarray] = []
    post_positions: list[np.ndarray] = []
    native_timestamps: list[tuple[str, int, int]] = []
    canonical_rows: list[dict] = []
    fatal_error: list[str] = []

    def pre_step(tick: int, ctx: el.StepContext) -> None:
        if fatal_error:
            return
        try:
            pos = np.asarray(ctx.read_component("drone.world_pos"), dtype=np.float64)
            vel = np.asarray(ctx.read_component("drone.world_vel"), dtype=np.float64)
            assert pos.shape == (7,) and pos.dtype == np.float64
            assert vel.shape == (6,) and vel.dtype == np.float64
            assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))
            if tick == 0:
                canonical_rows.append(
                    {
                        "step": 0,
                        "t_us": 0,
                        "y_m": float(pos[5]),
                        "z_m": float(pos[6]),
                        "vy_mps": float(vel[4]),
                        "native_ts": int(ctx.timestamp),
                    }
                )
            callback_order.append(("pre", int(tick)))
            pre_positions.append(pos.copy())
            native_timestamps.append(("pre", int(tick), int(ctx.timestamp)))
            ctx.write_component("drone.ext_ctrl", np.array([1.2 * 9.81, 0.0], dtype=np.float64))
            ctx.write_component("drone.gust_acc", np.array([3.0], dtype=np.float64))
        except Exception as exc:
            fatal_error.append(f"pre_step[{tick}]: {exc!r}")

    def post_step(tick: int, ctx: el.StepContext) -> None:
        if fatal_error:
            return
        try:
            pos = np.asarray(ctx.read_component("drone.world_pos"), dtype=np.float64)
            vel = np.asarray(ctx.read_component("drone.world_vel"), dtype=np.float64)
            assert pos.shape == (7,) and pos.dtype == np.float64
            assert vel.shape == (6,) and vel.dtype == np.float64
            assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))
            callback_order.append(("post", int(tick)))
            post_positions.append(pos.copy())
            native_timestamps.append(("post", int(tick), int(ctx.timestamp)))
            canonical_rows.append(
                {
                    "step": int(tick) + 1,
                    "t_us": (int(tick) + 1) * dt_us,
                    "y_m": float(pos[5]),
                    "z_m": float(pos[6]),
                    "vy_mps": float(vel[4]),
                    "native_ts": int(ctx.timestamp),
                }
            )
        except Exception as exc:
            fatal_error.append(f"post_step[{tick}]: {exc!r}")

    t0 = time.perf_counter()
    _run_world_native(
        w,
        sys_,
        simulation_rate=1_000_000.0 / dt_us,
        telemetry_rate=1_000_000.0 / dt_us,
        max_ticks=2,
        interactive=False,
        is_canceled=lambda: bool(fatal_error),
        pre_step=pre_step,
        post_step=post_step,
        db_path=str(db_dir),
        backend="cranelift",
    )
    wall_s = time.perf_counter() - t0

    assert not fatal_error
    assert callback_order == [("pre", 0), ("post", 0), ("pre", 1), ("post", 1)]
    assert [r["step"] for r in canonical_rows] == [0, 1, 2]
    assert [r["t_us"] for r in canonical_rows] == [0, 2000, 4000]
    # pre_step(0) sees x[0]; post_step(0) sees x[1]; pre_step(1) sees x[1]; post_step(1) sees x[2]
    assert np.allclose(pre_positions[0], [0, 0, 0, 1, 0, 0, 2.0], atol=1e-12)
    assert np.allclose(pre_positions[1], post_positions[0], atol=1e-12)
    assert post_positions[0][5] > 0.0
    assert post_positions[1][5] > post_positions[0][5]
    # Hover thrust balances gravity exactly on z
    assert abs(canonical_rows[2]["z_m"] - 2.0) < 1e-12

    (out_dir / "probe_trace.json").write_text(
        json.dumps(
            {
                "wall_s": wall_s,
                "callback_order": callback_order,
                "canonical_rows": canonical_rows,
                "native_timestamps": native_timestamps,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def test_callback_exception_sets_fatal_flag_and_cancels() -> None:
    out_dir = REPO_ROOT / "out" / "probe" / "exception_cancel"
    db_dir = out_dir / "db"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    w, sys_ = _build_probe_world()
    fatal_error: list[str] = []
    seen_ticks: list[int] = []

    def pre_step(tick: int, ctx: el.StepContext) -> None:
        if fatal_error:
            return
        try:
            seen_ticks.append(int(tick))
            if tick == 1:
                raise RuntimeError("deliberate callback failure")
            ctx.write_component("drone.ext_ctrl", np.array([1.2 * 9.81, 0.0], dtype=np.float64))
            ctx.write_component("drone.gust_acc", np.array([0.0], dtype=np.float64))
        except Exception as exc:
            fatal_error.append(str(exc))

    def post_step(tick: int, ctx: el.StepContext) -> None:
        if fatal_error:
            return

    _run_world_native(
        w,
        sys_,
        simulation_rate=500.0,
        telemetry_rate=500.0,
        max_ticks=20,
        interactive=False,
        is_canceled=lambda: bool(fatal_error),
        pre_step=pre_step,
        post_step=post_step,
        db_path=str(db_dir),
        backend="cranelift",
    )

    assert fatal_error == ["deliberate callback failure"]
    # Cancellation stops stepping well before max_ticks=20
    assert len(seen_ticks) <= 3
    complete = (not fatal_error) and (len(seen_ticks) == 20)
    assert complete is False
