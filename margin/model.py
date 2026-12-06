"""Frozen planar hover physical model, Elodin Body/six_dof world, and case contract."""

# IMPORTANT: Do NOT add `from __future__ import annotations` in this module!
# Elodin's `@el.map` and `@el.dataclass` inspect `Annotated[...]` metadata at
# decoration time; PEP 563 stringified annotations turn them into ForwardRef.

import copy
import math
import re
from typing import Any

import elodin as el
import jax.numpy as jnp
import numpy as np

from margin import ELODIN_RELEASE, MODEL_ID, UPSTREAM_COMMIT

CASE_SCHEMA_ID = "margin.recovery.case.v2"
EVIDENCE_MODE = "modeled_timing"
ONSET_US = 3_700_000
MIN_DURATION_US = 0
MAX_DURATION_US = 800_000
DURATION_STEP_US = 10_000
VALID_DT_US = (2000, 1000)
VALID_ROLES = ("reference", "candidate", "repair", "nominal")
VALID_POLICIES = ("latest", "fifo")

_RUN_ID_RE = re.compile(r"\A[a-z0-9_-]{1,80}\Z")
_CASE_ID_RE = re.compile(r"\Ad[0-9]{4}\Z")

MASS_KG = 1.2
INERTIA_KG_M2 = (0.02, 0.02, 0.04)
ARM_M = 0.18
PROJECTED_LEVER_M = ARM_M / math.sqrt(2.0)
GRAVITY_MPS2 = 9.81
DRAG_NS_PER_M = 0.18
THRUST_MIN_N = 0.0
THRUST_MAX_PER_ROTOR_N = 7.0
MOTOR_TAU_S = 0.03
HOVER_ROTOR_THRUST_N = MASS_KG * GRAVITY_MPS2 / 4.0
HOVER_TOTAL_THRUST_N = MASS_KG * GRAVITY_MPS2

HORIZON_US = 12_000_000
OBSERVATION_PERIOD_US = 20_000
GUIDANCE_PERIOD_US = 10_000
ATTITUDE_PERIOD_US = 4_000
SERVICE_US = 6_000
FIFO_CAPACITY = 64

GUIDANCE_KP_Y = 4.0
GUIDANCE_KD_Y = 2.8
GUIDANCE_KP_Z = 6.0
GUIDANCE_KD_Z = 4.0
HORIZONTAL_ACCEL_LIMIT_MPS2 = 4.0
VERTICAL_FEEDBACK_LIMIT_MPS2 = 3.0
ROLL_KP_NM = 0.8
ROLL_KD_NMS = 0.25
TILT_LIMIT_DEG = 35.0
TILT_LIMIT_RAD = math.radians(TILT_LIMIT_DEG)
TOTAL_THRUST_LIMIT_N = 28.0

GUST_START_US = 3_000_000
GUST_DURATION_US = 800_000
GUST_PEAK_ACCEL_MPS2 = 3.0

BOUNDARY_HALF_WIDTH_M = 0.75
EXCLUSION_RADIUS_M = 0.18
ALTITUDE_MIN_M = 0.5
ALTITUDE_MAX_M = 3.0
RECOVERY_START_US = 10_000_000
RECOVERY_POSITION_LIMIT_M = 0.1
RECOVERY_SPEED_LIMIT_MPS = 0.1
POSITION_GUARD_M = 0.002
SPEED_GUARD_MPS = 0.002
TILT_GUARD_RAD = 0.002

MODEL_CONSTANTS: dict[str, Any] = {
    "model_id": MODEL_ID,
    "mass_kg": MASS_KG,
    "inertia_kg_m2": [0.02, 0.02, 0.04],
    "arm_m": ARM_M,
    "gravity_mps2": GRAVITY_MPS2,
    "drag_ns_per_m": DRAG_NS_PER_M,
    "thrust_min_n": THRUST_MIN_N,
    "thrust_max_per_rotor_n": THRUST_MAX_PER_ROTOR_N,
    "motor_tau_s": MOTOR_TAU_S,
    "initial_position_m": [0.0, 0.0, 2.0],
    "initial_velocity_mps": [0.0, 0.0, 0.0],
    "initial_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
    "initial_angular_rate_radps": [0.0, 0.0, 0.0],
    "horizon_us": HORIZON_US,
    "observation_period_us": OBSERVATION_PERIOD_US,
    "guidance_period_us": GUIDANCE_PERIOD_US,
    "attitude_period_us": ATTITUDE_PERIOD_US,
    "service_us": SERVICE_US,
    "fifo_capacity": FIFO_CAPACITY,
    "guidance_kp_y": GUIDANCE_KP_Y,
    "guidance_kd_y": GUIDANCE_KD_Y,
    "guidance_kp_z": GUIDANCE_KP_Z,
    "guidance_kd_z": GUIDANCE_KD_Z,
    "horizontal_accel_limit_mps2": HORIZONTAL_ACCEL_LIMIT_MPS2,
    "vertical_feedback_limit_mps2": VERTICAL_FEEDBACK_LIMIT_MPS2,
    "roll_kp_nm": ROLL_KP_NM,
    "roll_kd_nms": ROLL_KD_NMS,
    "tilt_limit_deg": TILT_LIMIT_DEG,
    "total_thrust_limit_n": TOTAL_THRUST_LIMIT_N,
    "gust_start_us": GUST_START_US,
    "gust_duration_us": GUST_DURATION_US,
    "gust_peak_accel_mps2": GUST_PEAK_ACCEL_MPS2,
    "gust_scheme": "midpoint_held",
    "boundary_half_width_m": BOUNDARY_HALF_WIDTH_M,
    "exclusion_radius_m": EXCLUSION_RADIUS_M,
    "altitude_min_m": ALTITUDE_MIN_M,
    "altitude_max_m": ALTITUDE_MAX_M,
    "recovery_start_us": RECOVERY_START_US,
    "recovery_position_limit_m": RECOVERY_POSITION_LIMIT_M,
    "recovery_speed_limit_mps": RECOVERY_SPEED_LIMIT_MPS,
    "position_guard_m": POSITION_GUARD_M,
    "speed_guard_mps": SPEED_GUARD_MPS,
    "tilt_guard_rad": TILT_GUARD_RAD,
    "noise_mode": "none",
    "backend": "cranelift",
    "integrator": "RK4",
    "upstream_commit": UPSTREAM_COMMIT,
    "elodin_release": ELODIN_RELEASE,
}


class CaseValidationError(ValueError):
    """Raised when a case configuration violates the frozen MARGIN v2 contract."""


ExtCtrl = el.Annotated[
    el.jax.Array,
    el.Component("ext_ctrl", el.ComponentType(el.PrimitiveType.F64, (2,))),
]
GustAcc = el.Annotated[
    el.jax.Array,
    el.Component("gust_acc", el.ComponentType(el.PrimitiveType.F64, (1,))),
]


@el.dataclass
class HoverVehicle(el.Archetype):
    ext_ctrl: ExtCtrl
    gust_acc: GustAcc


@el.map
def hover_effector(
    pos: el.WorldPos,
    vel: el.WorldVel,
    ctrl: ExtCtrl,
    gust: GustAcc,
    force: el.Force,
) -> el.Force:
    """Compute world-frame spatial wrench from interval-averaged thrust/torque, gust, gravity, drag."""
    q = pos.angular()
    rot = q @ el.SpatialForce(
        torque=jnp.array([ctrl[1], 0.0, 0.0]),
        linear=jnp.array([0.0, 0.0, ctrl[0]]),
    )
    world_linear = (
        rot.linear()
        + jnp.array([0.0, MASS_KG * gust[0], -MASS_KG * GRAVITY_MPS2])
        - DRAG_NS_PER_M * vel.linear()
    )
    return force + el.SpatialForce(torque=rot.torque(), linear=world_linear)


def build_hover_world(dt_us: int = 2000) -> tuple[el.World, el.System]:
    """Build the native Elodin v0.22.0 Body + six_dof RK4 hover world."""
    if isinstance(dt_us, bool) or not isinstance(dt_us, int) or dt_us not in VALID_DT_US:
        raise CaseValidationError(f"physics_dt_us must be one of {VALID_DT_US}, got {dt_us!r}")

    world = el.World()
    world.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(
                    linear=np.array(MODEL_CONSTANTS["initial_position_m"], dtype=np.float64),
                ),
                world_vel=el.SpatialMotion(),
                inertia=el.SpatialInertia(
                    mass=MASS_KG,
                    inertia=np.array(MODEL_CONSTANTS["inertia_kg_m2"], dtype=np.float64),
                ),
            ),
            HoverVehicle(
                ext_ctrl=np.array([HOVER_TOTAL_THRUST_N, 0.0], dtype=np.float64),
                gust_acc=np.array([0.0], dtype=np.float64),
            ),
        ],
        name="drone",
    )
    system = el.six_dof(
        time_step=dt_us / 1_000_000.0,
        sys=hover_effector,
        integrator=el.Integrator.Rk4,
    )
    return world, system


def gust_accel_mps2(t_s: float) -> float:
    """Prescribed world +y gust-equivalent acceleration [m/s^2] at physical time t_s [s]."""
    t0 = GUST_START_US / 1_000_000.0
    dur = GUST_DURATION_US / 1_000_000.0
    if t0 <= t_s <= t0 + dur:
        s = math.sin(math.pi * (t_s - t0) / dur)
        return GUST_PEAK_ACCEL_MPS2 * s * s
    return 0.0


def advance_motor(
    f: float,
    u: float,
    dt_s: float,
    tau_s: float = MOTOR_TAU_S,
) -> tuple[float, float]:
    """Advance first-order motor lag over dt_s and return (f_next, f_avg)."""
    if dt_s <= 0.0 or not math.isfinite(dt_s):
        raise ValueError(f"dt_s must be positive and finite, got {dt_s!r}")
    if tau_s <= 0.0 or not math.isfinite(tau_s):
        raise ValueError(f"tau_s must be positive and finite, got {tau_s!r}")
    if not (math.isfinite(f) and math.isfinite(u)):
        raise ValueError(f"motor thrust/command must be finite, got f={f!r}, u={u!r}")
    r = math.exp(-dt_s / tau_s)
    f_next = u + (f - u) * r
    f_avg = u + (f - u) * (tau_s / dt_s) * (1.0 - r)
    return f_next, f_avg


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _exact_equal_json_value(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        # Require matching int vs float for integer constants (e.g. horizon_us)
        if isinstance(b, int) and not isinstance(a, int):
            return False
        return float(a) == float(b)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_exact_equal_json_value(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(
            _exact_equal_json_value(a[k], b[k]) for k in b
        )
    return type(a) is type(b) and a == b


def validate_case_dict(case: dict[str, Any]) -> dict[str, Any]:
    """Validate a case dictionary against the frozen margin.recovery.case.v2 contract."""
    if not isinstance(case, dict):
        raise CaseValidationError("case must be a JSON object")

    expected_keys = {
        "schema",
        "run_id",
        "case_id",
        "role",
        "policy",
        "onset_us",
        "duration_us",
        "physics_dt_us",
        "evidence_mode",
        "model",
    }
    actual_keys = set(case.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise CaseValidationError(f"case keys mismatch: missing={missing}, extra={extra}")

    if case["schema"] != CASE_SCHEMA_ID:
        raise CaseValidationError(f"invalid schema {case['schema']!r}, expected {CASE_SCHEMA_ID!r}")

    run_id = case["run_id"]
    if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id):
        raise CaseValidationError(f"invalid run_id {run_id!r}")

    case_id = case["case_id"]
    if not isinstance(case_id, str) or not _CASE_ID_RE.match(case_id):
        raise CaseValidationError(f"invalid case_id {case_id!r}")

    role = case["role"]
    if role not in VALID_ROLES:
        raise CaseValidationError(f"invalid role {role!r}, expected one of {VALID_ROLES}")

    policy = case["policy"]
    if policy not in VALID_POLICIES:
        raise CaseValidationError(f"invalid policy {policy!r}, expected one of {VALID_POLICIES}")

    onset_us = case["onset_us"]
    if not _is_strict_int(onset_us) or onset_us != ONSET_US:
        raise CaseValidationError(f"onset_us must be {ONSET_US}, got {onset_us!r}")

    duration_us = case["duration_us"]
    if (
        not _is_strict_int(duration_us)
        or duration_us < MIN_DURATION_US
        or duration_us > MAX_DURATION_US
        or duration_us % DURATION_STEP_US != 0
    ):
        raise CaseValidationError(
            f"duration_us must be integer in {MIN_DURATION_US}..{MAX_DURATION_US} "
            f"step {DURATION_STEP_US}, got {duration_us!r}"
        )

    expected_case_id = f"d{duration_us // 1000:04d}"
    if case_id != expected_case_id:
        raise CaseValidationError(
            f"case_id {case_id!r} does not match duration_us={duration_us} ({expected_case_id!r})"
        )

    physics_dt_us = case["physics_dt_us"]
    if not _is_strict_int(physics_dt_us) or physics_dt_us not in VALID_DT_US:
        raise CaseValidationError(
            f"physics_dt_us must be one of {VALID_DT_US}, got {physics_dt_us!r}"
        )

    if case["evidence_mode"] != EVIDENCE_MODE:
        raise CaseValidationError(
            f"evidence_mode must be {EVIDENCE_MODE!r}, got {case['evidence_mode']!r}"
        )

    if role in ("reference", "repair", "nominal") and policy != "latest":
        raise CaseValidationError(f"role {role!r} requires policy 'latest', got {policy!r}")
    if role == "candidate" and policy != "fifo":
        raise CaseValidationError(f"role 'candidate' requires policy 'fifo', got {policy!r}")
    if role == "nominal" and duration_us != 0:
        raise CaseValidationError(f"role 'nominal' requires duration_us == 0, got {duration_us}")

    model = case["model"]
    if not _exact_equal_json_value(model, MODEL_CONSTANTS):
        raise CaseValidationError("case.model does not match frozen MODEL_CONSTANTS")

    return case


def make_case_dict(
    *,
    role: str,
    duration_us: int,
    physics_dt_us: int = 2000,
    policy: str | None = None,
    attempt: int = 0,
    run_id: str | None = None,
    onset_us: int = ONSET_US,
) -> dict[str, Any]:
    """Construct and validate a frozen MARGIN v2 case dictionary."""
    if not _is_strict_int(duration_us):
        raise CaseValidationError(f"duration_us must be an integer, got {duration_us!r}")
    if not _is_strict_int(physics_dt_us):
        raise CaseValidationError(f"physics_dt_us must be an integer, got {physics_dt_us!r}")
    if not _is_strict_int(attempt) or attempt < 0:
        raise CaseValidationError(f"attempt must be a non-negative integer, got {attempt!r}")
    if role not in VALID_ROLES:
        raise CaseValidationError(f"invalid role {role!r}, expected one of {VALID_ROLES}")

    resolved_policy = ("fifo" if role == "candidate" else "latest") if policy is None else policy
    case_id = f"d{duration_us // 1000:04d}" if duration_us >= 0 else "invalid"
    resolved_run_id = (
        f"{case_id}-{role}-h{physics_dt_us}-a{attempt:02d}" if run_id is None else run_id
    )

    case: dict[str, Any] = {
        "schema": CASE_SCHEMA_ID,
        "run_id": resolved_run_id,
        "case_id": case_id,
        "role": role,
        "policy": resolved_policy,
        "onset_us": onset_us,
        "duration_us": duration_us,
        "physics_dt_us": physics_dt_us,
        "evidence_mode": EVIDENCE_MODE,
        "model": copy.deepcopy(MODEL_CONSTANTS),
    }
    return validate_case_dict(case)
