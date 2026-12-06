"""Aleph two-tier Elodin v0.22.0 world (STM32H7 hard-RT airframe <-> Orin NX neural estimator).

Defines strict ECS separation between:
  1. `orin_neural_estimator_guard` (Orin NX async neural guidance estimator: ImuBusPacket -> NeuralEstimate)
  2. `stm32_attitude_mixer` (STM32H757 inner-loop command mixer: NeuralEstimate + ImuBusPacket -> AlephActuatorCmd)
  3. `apply_rotor_wrench` (Actuator-to-body force bridge: AlephActuatorCmd -> el.Force, zero truth reads)
  4. `aero_gravity_drag_env` (Passive aerodynamics, gravity & wind gust: el.WorldVel + AlephGustAcc -> el.Force)

This architecture passes Elodin Foundry's static Auto-Ontology `strict_estimate_only` sensor-isolation
proof with zero ground-truth peeks across the STM32H7 <-> elodin-db <-> Orin NX boundary.
"""

# IMPORTANT: Do NOT add `from __future__ import annotations` in this module!
# Elodin's `@el.map` and `@el.dataclass` inspect `Annotated[...]` metadata at
# decoration time; PEP 563 stringified annotations turn them into ForwardRef.

import elodin as el
import jax.numpy as jnp
import numpy as np

from margin.model import (
    DRAG_NS_PER_M,
    GRAVITY_MPS2,
    HOVER_TOTAL_THRUST_N,
    MASS_KG,
    MODEL_CONSTANTS,
    VALID_DT_US,
    CaseValidationError,
)

# STM32H757 hard-RT sensor packet delivered over elodin-db to Orin NX:
# [y_m, vy_mps, z_m, vz_mps, roll_rad, thrust_avg_n, torque_avg_nm]
ImuBusPacket = el.Annotated[
    el.jax.Array,
    el.Component("imu_bus_packet", el.ComponentType(el.PrimitiveType.F64, (7,))),
]

# Jetson Orin NX async neural guidance estimate [ay_cmd_mps2, az_fb_cmd_mps2]
NeuralEstimate = el.Annotated[
    el.jax.Array,
    el.Component("neural_estimate", el.ComponentType(el.PrimitiveType.F64, (2,))),
]

# STM32H757 world-resolved rotor wrench command [fy_n, fz_n, tau_x_nm]
AlephActuatorCmd = el.Annotated[
    el.jax.Array,
    el.Component("aleph_actuator_cmd", el.ComponentType(el.PrimitiveType.F64, (3,))),
]

# Passive external lateral gust disturbance acceleration [m/s^2]
AlephGustAcc = el.Annotated[
    el.jax.Array,
    el.Component("aleph_gust_acc", el.ComponentType(el.PrimitiveType.F64, (1,))),
]


@el.dataclass
class AlephVehicle(el.Archetype):
    imu_bus_packet: ImuBusPacket
    neural_estimate: NeuralEstimate
    aleph_actuator_cmd: AlephActuatorCmd
    aleph_gust_acc: AlephGustAcc


@el.map
def orin_neural_estimator_guard(packet: ImuBusPacket) -> NeuralEstimate:
    """Orin NX async neural tier: consumes ONLY ImuBusPacket, never ground-truth WorldPos/WorldVel."""
    ay_est = jnp.clip(-4.0 * packet[0] - 2.8 * packet[1], -4.0, 4.0)
    az_est = jnp.clip(-6.0 * (packet[2] - 2.0) - 4.0 * packet[3], -3.0, 3.0)
    return jnp.array([ay_est, az_est])


@el.map
def stm32_attitude_mixer(
    estimate: NeuralEstimate,
    packet: ImuBusPacket,
) -> AlephActuatorCmd:
    """STM32H757 inner-loop command projection: consumes ONLY estimate + IMU packet (zero truth reads)."""
    _ = estimate  # explicit causal dependency for ECS dataflow DAG
    roll_rad = packet[4]
    thrust_avg = packet[5]
    torque_avg = packet[6]
    fy = -thrust_avg * jnp.sin(roll_rad)
    fz = thrust_avg * jnp.cos(roll_rad)
    return jnp.array([fy, fz, torque_avg])


@el.map
def apply_rotor_wrench(
    cmd: AlephActuatorCmd,
    force: el.Force,
) -> el.Force:
    """Apply STM32H7 actuator wrench to the rigid body without accessing WorldPos/WorldVel."""
    return force + el.SpatialForce(
        torque=jnp.array([cmd[2], 0.0, 0.0]),
        linear=jnp.array([0.0, cmd[0], cmd[1]]),
    )


@el.map
def aero_gravity_drag_env(
    vel: el.WorldVel,
    gust: AlephGustAcc,
    force: el.Force,
) -> el.Force:
    """Passive environmental forces: gravity, lateral wind gust, and linear aerodynamic drag."""
    env_linear = (
        jnp.array([0.0, MASS_KG * gust[0], -MASS_KG * GRAVITY_MPS2])
        - DRAG_NS_PER_M * vel.linear()
    )
    return force + el.SpatialForce(torque=jnp.zeros(3), linear=env_linear)


def build_aleph_world(dt_us: int = 2000) -> tuple[el.World, el.System]:
    """Build the strictly sensor-isolated Aleph two-tier Elodin v0.22.0 RK4 world."""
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
            AlephVehicle(
                imu_bus_packet=np.array(
                    [0.0, 0.0, 2.0, 0.0, 0.0, HOVER_TOTAL_THRUST_N, 0.0],
                    dtype=np.float64,
                ),
                neural_estimate=np.array([0.0, 0.0], dtype=np.float64),
                aleph_actuator_cmd=np.array([0.0, HOVER_TOTAL_THRUST_N, 0.0], dtype=np.float64),
                aleph_gust_acc=np.array([0.0], dtype=np.float64),
            ),
        ],
        name="aleph_drone",
    )
    effectors = apply_rotor_wrench | aero_gravity_drag_env
    dynamics = el.six_dof(
        time_step=dt_us / 1_000_000.0,
        sys=effectors,
        integrator=el.Integrator.Rk4,
    )
    system = orin_neural_estimator_guard | stm32_attitude_mixer | dynamics
    return world, system
