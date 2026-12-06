"""Gate G04: Frozen physical model constants, actuator lag, native Body/six_dof signs & commissioning."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Callable

import elodin as el
import jsonschema
import numpy as np
import pytest

from margin.model import (
    DRAG_NS_PER_M,
    GRAVITY_MPS2,
    HOVER_TOTAL_THRUST_N,
    MASS_KG,
    MODEL_CONSTANTS,
    MOTOR_TAU_S,
    CaseValidationError,
    advance_motor,
    build_hover_world,
    gust_accel_mps2,
    make_case_dict,
    validate_case_dict,
)
from margin.run import evaluate_case
from margin.runtime import REPO_ROOT, allocate_port_block


def _run_native_steps(
    tmp_path: Path,
    *,
    dt_us: int,
    max_ticks: int,
    ext_ctrl_fn: Callable[[int], tuple[float, float]],
    gust_fn: Callable[[int], float],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Run build_hover_world for max_ticks with scripted ext_ctrl & gust; return [(pos, vel), ...]."""
    world, system = build_hover_world(dt_us=dt_us)
    states: list[tuple[np.ndarray, np.ndarray]] = []
    fatal: list[str] = []

    def pre_step(tick: int, ctx: el.StepContext) -> None:
        if fatal:
            return
        try:
            if tick == 0:
                p0 = np.asarray(ctx.read_component("drone.world_pos"), dtype=np.float64).copy()
                v0 = np.asarray(ctx.read_component("drone.world_vel"), dtype=np.float64).copy()
                states.append((p0, v0))
            thrust, torque = ext_ctrl_fn(int(tick))
            gust = gust_fn(int(tick))
            ctx.write_component("drone.ext_ctrl", np.array([thrust, torque], dtype=np.float64))
            ctx.write_component("drone.gust_acc", np.array([gust], dtype=np.float64))
        except Exception as exc:
            fatal.append(repr(exc))

    def post_step(tick: int, ctx: el.StepContext) -> None:
        if fatal:
            return
        try:
            p = np.asarray(ctx.read_component("drone.world_pos"), dtype=np.float64).copy()
            v = np.asarray(ctx.read_component("drone.world_vel"), dtype=np.float64).copy()
            states.append((p, v))
        except Exception as exc:
            fatal.append(repr(exc))

    prev_argv = list(sys.argv)
    prev_path = os.environ.get("PATH", "")
    tools_bin = str((REPO_ROOT / ".tools" / "bin").resolve())
    port = allocate_port_block(4)
    db_dir = tmp_path / "db"
    db_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        sys.argv = ["margin-model-test", "run", f"127.0.0.1:{port}"]
        if tools_bin not in prev_path.split(os.pathsep):
            os.environ["PATH"] = f"{tools_bin}{os.pathsep}{prev_path}"
        world.run(
            system,
            simulation_rate=1_000_000.0 / dt_us,
            telemetry_rate=1_000_000.0 / dt_us,
            max_ticks=max_ticks,
            interactive=False,
            is_canceled=lambda: bool(fatal),
            pre_step=pre_step,
            post_step=post_step,
            db_path=str(db_dir),
            backend="cranelift",
        )
    finally:
        sys.argv = prev_argv
        os.environ["PATH"] = prev_path

    assert not fatal
    assert len(states) == max_ticks + 1
    return states


def test_model_constants_match_case_schema_bit_for_bit() -> None:
    schema = json.loads((REPO_ROOT / "contracts" / "case.schema.json").read_text(encoding="utf-8"))
    schema_const = schema["properties"]["model"]["const"]
    assert MODEL_CONSTANTS == schema_const
    for key, val in schema_const.items():
        assert type(MODEL_CONSTANTS[key]) is type(val), f"type mismatch on {key}"

    for name in ("nominal", "reference", "candidate", "repair"):
        provided = json.loads(
            (REPO_ROOT / "contracts" / f"case.{name}.json").read_text(encoding="utf-8")
        )
        validate_case_dict(provided)
        jsonschema.validate(provided, schema)


def test_make_case_dict_validation_rules() -> None:
    schema = json.loads((REPO_ROOT / "contracts" / "case.schema.json").read_text(encoding="utf-8"))
    for role, dur in (
        ("nominal", 0),
        ("reference", 500_000),
        ("candidate", 500_000),
        ("repair", 500_000),
    ):
        case = make_case_dict(role=role, duration_us=dur, physics_dt_us=2000)
        jsonschema.validate(case, schema)

    # Off-grid duration, out-of-range duration, bad dt, role/policy mismatch, nonzero nominal
    with pytest.raises(CaseValidationError):
        make_case_dict(role="reference", duration_us=505_000)
    with pytest.raises(CaseValidationError):
        make_case_dict(role="reference", duration_us=810_000)
    with pytest.raises(CaseValidationError):
        make_case_dict(role="reference", duration_us=-10_000)
    with pytest.raises(CaseValidationError):
        make_case_dict(role="reference", duration_us=500_000, physics_dt_us=500)
    with pytest.raises(CaseValidationError):
        make_case_dict(role="reference", duration_us=500_000, policy="fifo")
    with pytest.raises(CaseValidationError):
        make_case_dict(role="candidate", duration_us=500_000, policy="latest")
    with pytest.raises(CaseValidationError):
        make_case_dict(role="nominal", duration_us=10_000)

    # Tampered model constant is rejected
    bad = make_case_dict(role="reference", duration_us=500_000)
    bad["model"]["mass_kg"] = 1.25
    with pytest.raises(CaseValidationError):
        validate_case_dict(bad)


def test_advance_motor_analytical_and_substep_consistency() -> None:
    # Steady hover
    f_next, f_avg = advance_motor(2.943, 2.943, 0.002, MOTOR_TAU_S)
    assert f_next == pytest.approx(2.943, abs=1e-15)
    assert f_avg == pytest.approx(2.943, abs=1e-15)

    # Step response matches analytical integral and two 1ms substeps
    f0, u = 2.0, 5.0
    f_next_2ms, f_avg_2ms = advance_motor(f0, u, 0.002, MOTOR_TAU_S)
    f_mid, f_avg_a = advance_motor(f0, u, 0.001, MOTOR_TAU_S)
    f_end, f_avg_b = advance_motor(f_mid, u, 0.001, MOTOR_TAU_S)
    assert f_end == pytest.approx(f_next_2ms, abs=1e-14)
    assert 0.5 * (f_avg_a + f_avg_b) == pytest.approx(f_avg_2ms, abs=1e-14)
    assert f0 < f_avg_2ms < f_next_2ms < u


def test_gust_profile_bounds_and_peak() -> None:
    assert gust_accel_mps2(0.0) == 0.0
    assert gust_accel_mps2(2.999) == 0.0
    assert gust_accel_mps2(3.0) == pytest.approx(0.0, abs=1e-15)
    assert gust_accel_mps2(3.4) == pytest.approx(3.0, abs=1e-15)
    assert gust_accel_mps2(3.8) == pytest.approx(0.0, abs=1e-15)
    assert gust_accel_mps2(3.801) == 0.0
    assert gust_accel_mps2(3.2) == pytest.approx(1.5, abs=1e-14)
    assert gust_accel_mps2(3.6) == pytest.approx(1.5, abs=1e-14)
    assert gust_accel_mps2(3.2) == pytest.approx(gust_accel_mps2(3.6), abs=1e-14)


def test_native_hover_equilibrium_and_planar_invariants(tmp_path: Path) -> None:
    states = _run_native_steps(
        tmp_path / "hover",
        dt_us=2000,
        max_ticks=50,
        ext_ctrl_fn=lambda _: (HOVER_TOTAL_THRUST_N, 0.0),
        gust_fn=lambda _: 0.0,
    )
    for pos, vel in states:
        qx, qy, qz, qw, x, y, z = pos
        wx, wy, wz, vx, vy, vz = vel
        assert abs(x) <= 1e-12 and abs(y) <= 1e-12 and abs(z - 2.0) <= 1e-12
        assert abs(vx) <= 1e-12 and abs(vy) <= 1e-12 and abs(vz) <= 1e-12
        assert abs(wx) <= 1e-12 and abs(wy) <= 1e-12 and abs(wz) <= 1e-12
        assert abs(qx) <= 1e-12 and abs(qy) <= 1e-12 and abs(qz) <= 1e-12
        assert abs(math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) - 1.0) <= 1e-12


def test_native_roll_torque_signs_and_mirror_symmetry(tmp_path: Path) -> None:
    pos_roll = _run_native_steps(
        tmp_path / "roll_pos",
        dt_us=2000,
        max_ticks=25,
        ext_ctrl_fn=lambda _: (HOVER_TOTAL_THRUST_N, +0.05),
        gust_fn=lambda _: 0.0,
    )
    neg_roll = _run_native_steps(
        tmp_path / "roll_neg",
        dt_us=2000,
        max_ticks=25,
        ext_ctrl_fn=lambda _: (HOVER_TOTAL_THRUST_N, -0.05),
        gust_fn=lambda _: 0.0,
    )
    p_pos, v_pos = pos_roll[-1]
    p_neg, v_neg = neg_roll[-1]

    phi_pos = 2.0 * math.atan2(p_pos[0], p_pos[3])
    phi_neg = 2.0 * math.atan2(p_neg[0], p_neg[3])

    # Positive torque about +x -> +wx, +phi, leans +z body thrust toward -y world -> y < 0, vy < 0
    assert v_pos[0] > 0.0
    assert phi_pos > 0.0
    assert p_pos[5] < 0.0 and v_pos[4] < 0.0

    # Negative torque -> exact mirror symmetry in phi, wx, y, vy and identical z
    assert phi_neg == pytest.approx(-phi_pos, abs=1e-12)
    assert v_neg[0] == pytest.approx(-v_pos[0], abs=1e-12)
    assert p_neg[5] == pytest.approx(-p_pos[5], abs=1e-12)
    assert v_neg[4] == pytest.approx(-v_pos[4], abs=1e-12)
    assert p_neg[6] == pytest.approx(p_pos[6], abs=1e-12)


def test_native_gust_and_drag_match_analytic_ode(tmp_path: Path) -> None:
    dt_us = 2000
    steps = 100
    a_gust = 3.0
    states = _run_native_steps(
        tmp_path / "gust_drag",
        dt_us=dt_us,
        max_ticks=steps,
        ext_ctrl_fn=lambda _: (HOVER_TOTAL_THRUST_N, 0.0),
        gust_fn=lambda _: a_gust,
    )
    t_final = steps * dt_us / 1_000_000.0
    # Exact analytic solution for m*vy_dot = m*a_gust - c*vy, vy(0) = 0, y(0) = 0
    alpha = DRAG_NS_PER_M / MASS_KG
    vy_exact = (a_gust / alpha) * (1.0 - math.exp(-alpha * t_final))
    y_exact = (a_gust / alpha) * (t_final - (1.0 - math.exp(-alpha * t_final)) / alpha)

    p_end, v_end = states[-1]
    assert v_end[4] == pytest.approx(vy_exact, abs=1e-10)
    assert p_end[5] == pytest.approx(y_exact, abs=1e-10)
    assert abs(p_end[6] - 2.0) <= 1e-12
    # Drag keeps speed strictly below dragless a_gust * t_final
    assert v_end[4] < a_gust * t_final


def test_nominal_commissioning_passes_with_clearance_and_matches_reference_calc(
    tmp_path: Path,
) -> None:
    nom_case = make_case_dict(role="nominal", duration_us=0, physics_dt_us=2000)
    fifo_case = make_case_dict(role="candidate", duration_us=0, physics_dt_us=2000)

    nom_summary = evaluate_case(nom_case, tmp_path / "nominal")
    fifo_summary = evaluate_case(fifo_case, tmp_path / "candidate")

    assert nom_summary["complete"] is True
    assert nom_summary["valid"] is True
    assert nom_summary["pass"] is True
    assert nom_summary["overall"] == "PASS"
    assert nom_summary["metrics"]["clearance_m"] >= 0.10

    # No-pause FIFO and latest produce bit-identical traces & metrics
    assert fifo_summary["complete"] is True
    assert fifo_summary["valid"] is True
    assert fifo_summary["overall"] == "PASS"
    assert fifo_summary["files"]["trace_sha256"] == nom_summary["files"]["trace_sha256"]
    assert fifo_summary["files"]["events_sha256"] == nom_summary["files"]["events_sha256"]

    # Scientific cross-check against independent planar reference calculation (< 0.1 mm)
    ref_calc_path = REPO_ROOT / "reference_calc" / "planar_clean_case.json"
    if ref_calc_path.is_file():
        ref_data = json.loads(ref_calc_path.read_text(encoding="utf-8"))
        ref_nom_2ms = next(r for r in ref_data["nominal"] if r["dt_us"] == 2000)
        assert abs(nom_summary["metrics"]["clearance_m"] - ref_nom_2ms["clearance"]) < 1e-4
