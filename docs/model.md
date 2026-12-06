# Physical Model & Worker Contract (`hover_yz_roll_v2`)

## 1. Rigid-Body Dynamics (Native Elodin `Body` + `six_dof(Rk4)`)

The vehicle hovers at world position `[0.0, 0.0, 2.0] m` in **ENU** coordinates (`x` East/forward, `y` North/left, `z` Up). Symmetric per-rotor group actuation restricts motion to lateral `y`, vertical `z`, and roll `phi = 2 * atan2(qx, qw)` about world/body `x`. Elodin's native `el.Body` + `el.six_dof(integrator=el.Integrator.Rk4)` integrates the full 6-DOF rigid body; the planar invariant `|x|, |vx|, |qy|, |qz|, |wy|, |wz| <= 1e-9` and unit quaternion `|norm(q) - 1| <= 1e-8` are enforced on every canonical trace row (`0.00e+00` and `2.22e-16` measured in native runs).

| Parameter | Frozen Value |
|---|---|
| Mass; Principal Inertia | `1.2 kg`; `diag(0.020, 0.020, 0.040) kg·m²` |
| Rotor arm; Projected lever | `0.18 m`; `a = 0.18 / sqrt(2) m` |
| Gravity; World linear drag | `9.81 m/s²`; `F_drag = -0.18 · v_world N` |
| Per-rotor thrust bounds; Lag | `[0.0, 7.0] N`; `tau = 0.030 s` |
| Initial hover rotor thrust / command | `m·g / 4 = 2.943 N` |
| Mission horizon; Physics `dt` | `12,000,000 us` (`12 s`); base `2,000 us` (`500 Hz`), refinement `1,000 us` (`1000 Hz`) |
| Observation / Guidance / Attitude periods | `20,000 us` (`50 Hz`) / `10,000 us` (`100 Hz`) / `4,000 us` (`250 Hz`) |
| Worker service demand; Pause onset | `6,000 us` non-preemptive; fixed onset `3,700,000 us` (`3.70 s`) |
| Corridor boundary planes; Exclusion radius | `y = ±0.75 m`; `0.18 m` declared exclusion radius (`clearance = 0.57 - |y|`) |
| Prescribed gust-equivalent force | `a_y(t) = 3 · sin²(π·(t - 3.0)/0.8) m/s²` on `[3.0, 3.8] s`, evaluated at interval midpoint and held over `[t, t+dt)` |

### Effector Purity & Actuator Averaging
`el.six_dof` clears `Force` prior to calling effectors at each RK4 stage. `margin/model.py` therefore writes held interval-averaged `[T_avg, tau_avg]` (`float64[2]`) and midpoint gust acceleration `[a_y_mid]` (`float64[1]`) in `pre_step`, and advances the paired first-order motor states (`f_plus`, `f_minus`) **once per step outside RK4 stages**:
- `r = exp(-dt / tau)`
- `f_avg = u + (f - u) · (tau / dt) · (1 - r)`
- `f_next = u + (f - u) · r`
- `T_avg = 2 · (f_plus_avg + f_minus_avg)`, `tau_avg = 2 · a · (f_plus_avg - f_minus_avg)`

Inside `hover_effector`, the stage quaternion `q` (scalar-last `xyzw`, body-to-world) rotates the body wrench `[0, 0, T_avg]` / `[tau_avg, 0, 0]` via `q @ el.SpatialForce(...)`, adding world gravity `[0, 0, -m·g]`, prescribed midpoint gust `[0, m·a_y_mid, 0]`, and stage-dependent world drag `-0.18 · v_world`.

## 2. Multirate Controller & Observation-Worker Contract

- **Inner attitude channel (`250 Hz`, `4 ms`)**: Uses current native `(phi, omega_x)` as an independent healthy inner loop: `tau_x = -0.8·sin(phi - phi_des) - 0.25·omega_x`, split symmetrically into per-rotor group commands `u_plus`, `u_minus` clipped to `[0, 7] N`.
- **Outer guidance channel (`100 Hz`, `10 ms`)**: Uses **only** the freshest completed branch-local observation `(y_hat, vy_hat, z_hat, vz_hat)` from the observation worker (initial bootstrap ID `-1` at `t = 0`):
  - `ay_cmd = clip(-4·y_hat - 2.8·vy_hat, -4, 4)`
  - `az_total = clip(-6·(z_hat - 2) - 4·vz_hat, -3, 3) + g`
  - `phi_des = clip(-atan2(ay_cmd, az_total), -35°, 35°)`
  - `T_des = clip(m·(-ay_cmd·sin(phi) + az_total·cos(phi)), 0, 28)`
- **Queue policies under half-open pause `[onset, onset + duration)`**:
  - **FIFO (`candidate`)**: Retains up to 64 waiting captures in order; unexpected overflow is `INVALID`, never silently dropped.
  - **Latest-pending (`reference`, `repair`, `nominal`)**: Retains 1 waiting slot; a newer capture replaces the waiting item (emitting a `replace` event), while an active job is **never canceled** and always completes its `6,000 us` of available service.
- **Per-boundary precedence (`pre_step` at `t = k·dt`)**:
  1. Credit preceding interval `[t - dt, t)` if active and unpaused; publish `ready` (strictly increasing capture ID).
  2. Evaluate current pause availability.
  3. Capture own-branch `[y, z]`, `[vy, vz]` if `t % 20,000 == 0` (`t < horizon`).
  4. Dispatch if idle, waiting non-empty, and unpaused (at shared pause-end/capture boundary, **capture precedes dispatch**).
  5. Run guidance if `t % 10,000 == 0`; run attitude if `t % 4,000 == 0`.
  6. Compute interval motor averages, advance motor state, and write held inputs for native RK4 integration.
  7. `post_step(k, ctx)` records canonical row `(k+1, (k+1)·dt)` tagged with the command and observation IDs applied over the **ending interval** `[k·dt, (k+1)·dt)`. A `10 ms` guidance release never relabels the `8 ms` attitude command still driving `[10, 12) ms`.

## 3. Input-Contract Boundary for Real Integrations

Each worker job in this benchmark processes a **complete, independently usable state snapshot**, so replacing a waiting observation discards stale state rather than dropping an increment needed to integrate state forward. Before adopting latest-pending on a real flight estimator or inference boundary, engineers must establish that its queued inputs are independently usable snapshots; incremental sensors requiring every sample constitute a different integration contract.
