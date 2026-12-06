"""Deterministic tick-exact observation worker and event log for MARGIN v2."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence


class QueueOverflowError(RuntimeError):
    """Raised when the FIFO waiting queue exceeds its bounded capacity."""


class TimingInvariantError(RuntimeError):
    """Raised when scheduler boundary timing or monotonicity is violated."""


@dataclass(frozen=True, slots=True)
class ObservationSnapshot:
    """Branch-local state observation captured by the observation worker."""

    observation_id: int
    capture_t_us: int
    ready_t_us: int | None
    y: float
    vy: float
    z: float
    vz: float


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


class ObservationWorker:
    """Single-worker deterministic observation scheduler with FIFO or latest-pending queue.

    Boundary order at t = k * dt_us (0 <= t < horizon_us):
      1. Credit preceding interval [t - dt_us, t) available service to active job;
         if remaining service reaches 0, emit `ready` and update completed cache
         only if observation_id is strictly newer.
      2. Establish current pause availability: paused = any(a <= t < b for a, b in pauses).
      3. If t % observation_period_us == 0 and t < horizon_us: capture branch-local
         snapshot (y, vy, z, vz), emit `capture`, then:
         - `latest`: if waiting slot is occupied, emit `replace(old, new)` and overwrite;
           active job is never canceled.
         - `fifo`: if len(waiting) >= fifo_capacity, raise QueueOverflowError; else append.
      4. Dispatch: if active is None and waiting is non-empty and not paused:
         pop oldest waiting item, emit `start(obs_id, required_service_us=service_us)`,
         set remaining service to service_us. (Capture precedes dispatch at shared boundary.)
    """

    def __init__(
        self,
        policy: str,
        pauses: Sequence[tuple[int, int]] = (),
        *,
        dt_us: int = 2000,
        horizon_us: int = 12_000_000,
        observation_period_us: int = 20_000,
        service_us: int = 6_000,
        fifo_capacity: int = 64,
        initial_state: tuple[float, float, float, float] = (0.0, 0.0, 2.0, 0.0),
    ) -> None:
        if policy not in ("latest", "fifo"):
            raise ValueError(f"unsupported queue policy {policy!r}; expected 'latest' or 'fifo'")
        for name, val in (
            ("dt_us", dt_us),
            ("horizon_us", horizon_us),
            ("observation_period_us", observation_period_us),
            ("service_us", service_us),
            ("fifo_capacity", fifo_capacity),
        ):
            if not _is_strict_int(val) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        if horizon_us % dt_us != 0:
            raise ValueError(f"horizon_us ({horizon_us}) must be a multiple of dt_us ({dt_us})")
        if observation_period_us % dt_us != 0:
            raise ValueError(
                f"observation_period_us ({observation_period_us}) must be a multiple of dt_us ({dt_us})"
            )
        if service_us % dt_us != 0:
            raise ValueError(f"service_us ({service_us}) must be a multiple of dt_us ({dt_us})")

        validated_pauses: list[tuple[int, int]] = []
        for interval in pauses:
            if len(interval) != 2:
                raise ValueError(f"pause interval must be (start_us, end_us), got {interval!r}")
            start_us, end_us = interval
            if not (_is_strict_int(start_us) and _is_strict_int(end_us)):
                raise ValueError(f"pause boundaries must be integers, got {interval!r}")
            if start_us < 0 or end_us < start_us:
                raise ValueError(f"invalid pause interval {interval!r}")
            if start_us % dt_us != 0 or end_us % dt_us != 0:
                raise ValueError(f"pause interval {interval!r} must lie on dt_us={dt_us} grid")
            if end_us > start_us:
                validated_pauses.append((start_us, end_us))

        if len(initial_state) != 4 or not all(math.isfinite(float(v)) for v in initial_state):
            raise ValueError(f"initial_state must be 4 finite floats, got {initial_state!r}")

        self.policy = policy
        self.pauses: tuple[tuple[int, int], ...] = tuple(validated_pauses)
        self.dt_us = dt_us
        self.horizon_us = horizon_us
        self.observation_period_us = observation_period_us
        self.service_us = service_us
        self.fifo_capacity = fifo_capacity

        y0, vy0, z0, vz0 = (float(v) for v in initial_state)
        self.bootstrap = ObservationSnapshot(
            observation_id=-1,
            capture_t_us=0,
            ready_t_us=0,
            y=y0,
            vy=vy0,
            z=z0,
            vz=vz0,
        )
        self.completed: ObservationSnapshot = self.bootstrap
        self.observations_by_id: dict[int, ObservationSnapshot] = {-1: self.bootstrap}

        self.active: ObservationSnapshot | None = None
        self.remaining_service_us: int = 0
        self.waiting: deque[ObservationSnapshot] = deque()

        self._next_event_seq: int = 0
        self._last_t_us: int | None = None
        self._finished: bool = False
        self.events: list[dict[str, Any]] = []

        self.captures_count: int = 0
        self.replacements_count: int = 0
        self.starts_count: int = 0
        self.completions_count: int = 0
        self.guidance_calls_count: int = 0
        self.attitude_commands_count: int = 0

    def is_paused(self, t_us: int) -> bool:
        """Return True iff t_us lies in any half-open pause interval [start, end)."""
        return any(start <= t_us < end for start, end in self.pauses)

    def _emit(self, t_us: int, kind: str, **payload: Any) -> dict[str, Any]:
        if self.events and t_us < self.events[-1]["t_us"]:
            raise TimingInvariantError(
                f"non-monotonic event time {t_us} after {self.events[-1]['t_us']}"
            )
        event: dict[str, Any] = {
            "event_seq": self._next_event_seq,
            "t_us": t_us,
            "kind": kind,
            **payload,
        }
        self._next_event_seq += 1
        self.events.append(event)
        return event

    def _credit_preceding_interval(self, t_us: int) -> None:
        if t_us <= 0 or self.active is None:
            return
        prev_t_us = t_us - self.dt_us
        if self.is_paused(prev_t_us):
            return
        self.remaining_service_us -= self.dt_us
        if self.remaining_service_us < 0:
            raise TimingInvariantError(
                f"negative remaining service ({self.remaining_service_us} us) at t_us={t_us}"
            )
        if self.remaining_service_us == 0:
            done = self.active
            self.active = None
            ready_obs = ObservationSnapshot(
                observation_id=done.observation_id,
                capture_t_us=done.capture_t_us,
                ready_t_us=t_us,
                y=done.y,
                vy=done.vy,
                z=done.z,
                vz=done.vz,
            )
            self.completions_count += 1
            self._emit(t_us, "ready", observation_id=done.observation_id)
            if ready_obs.observation_id > self.completed.observation_id:
                self.completed = ready_obs
                self.observations_by_id[ready_obs.observation_id] = ready_obs

    def step_boundary(
        self,
        t_us: int,
        state_y_vy_z_vz: tuple[float, float, float, float],
    ) -> ObservationSnapshot:
        """Advance worker state through exact pre_step boundary order at t_us."""
        if self._finished:
            raise TimingInvariantError("step_boundary called after finish_horizon")
        if not _is_strict_int(t_us) or t_us < 0 or t_us >= self.horizon_us:
            raise TimingInvariantError(
                f"step_boundary t_us={t_us!r} outside [0, {self.horizon_us})"
            )
        if self._last_t_us is None:
            if t_us != 0:
                raise TimingInvariantError(f"first step_boundary must be at t_us=0, got {t_us}")
        elif t_us != self._last_t_us + self.dt_us:
            raise TimingInvariantError(
                f"expected t_us={self._last_t_us + self.dt_us}, got {t_us}"
            )
        self._last_t_us = t_us

        # 1. Credit preceding interval's available service and complete finished active job.
        self._credit_preceding_interval(t_us)

        # 2. Establish current pause availability.
        paused = self.is_paused(t_us)

        # 3. Capture if due (and replace/append waiting queue).
        if t_us % self.observation_period_us == 0:
            y, vy, z, vz = (float(v) for v in state_y_vy_z_vz)
            if not (math.isfinite(y) and math.isfinite(vy) and math.isfinite(z) and math.isfinite(vz)):
                raise TimingInvariantError(
                    f"non-finite capture state at t_us={t_us}: {(y, vy, z, vz)!r}"
                )
            obs_id = t_us // self.observation_period_us
            obs = ObservationSnapshot(
                observation_id=obs_id,
                capture_t_us=t_us,
                ready_t_us=None,
                y=y,
                vy=vy,
                z=z,
                vz=vz,
            )
            self.observations_by_id[obs_id] = obs
            self.captures_count += 1
            self._emit(
                t_us,
                "capture",
                observation_id=obs_id,
                position_m=[y, z],
                velocity_mps=[vy, vz],
            )
            if self.policy == "latest":
                if self.waiting:
                    old = self.waiting.popleft()
                    self.replacements_count += 1
                    self._emit(
                        t_us,
                        "replace",
                        old_observation_id=old.observation_id,
                        new_observation_id=obs_id,
                    )
                self.waiting.append(obs)
            else:
                if len(self.waiting) >= self.fifo_capacity:
                    raise QueueOverflowError(
                        f"FIFO waiting queue overflow at t_us={t_us} (capacity={self.fifo_capacity})"
                    )
                self.waiting.append(obs)

        # 4. Dispatch if idle, waiting is non-empty, and not paused.
        if self.active is None and self.waiting and not paused:
            job = self.waiting.popleft()
            self.active = job
            self.remaining_service_us = self.service_us
            self.starts_count += 1
            self._emit(
                t_us,
                "start",
                observation_id=job.observation_id,
                required_service_us=self.service_us,
            )

        return self.completed

    def record_guidance(
        self,
        *,
        t_us: int,
        guidance_id: int,
        observation_id: int,
        desired_roll_rad: float,
        desired_total_thrust_n: float,
    ) -> dict[str, Any]:
        """Record a guidance event with exact Fields_and_Events.txt Section 3 schema."""
        if self._finished:
            raise TimingInvariantError("record_guidance called after finish_horizon")
        self.guidance_calls_count += 1
        return self._emit(
            t_us,
            "guidance",
            guidance_id=guidance_id,
            observation_id=observation_id,
            desired_roll_rad=float(desired_roll_rad),
            desired_total_thrust_n=float(desired_total_thrust_n),
        )

    def record_command(
        self,
        *,
        t_us: int,
        command_id: int,
        guidance_id: int,
        observation_id: int,
        command_plus_n: float,
        command_minus_n: float,
        saturated: bool,
    ) -> dict[str, Any]:
        """Record an attitude command event with exact Fields_and_Events.txt Section 3 schema."""
        if self._finished:
            raise TimingInvariantError("record_command called after finish_horizon")
        self.attitude_commands_count += 1
        return self._emit(
            t_us,
            "command",
            command_id=command_id,
            guidance_id=guidance_id,
            observation_id=observation_id,
            command_plus_n=float(command_plus_n),
            command_minus_n=float(command_minus_n),
            saturated=bool(saturated),
        )

    def finish_horizon(self, t_us: int) -> None:
        """Credit terminal interval service at t_us == horizon_us without releasing new events."""
        if self._finished:
            raise TimingInvariantError("finish_horizon called more than once")
        if t_us != self.horizon_us:
            raise TimingInvariantError(
                f"finish_horizon requires t_us == horizon_us ({self.horizon_us}), got {t_us}"
            )
        if self._last_t_us != t_us - self.dt_us:
            raise TimingInvariantError(
                f"finish_horizon at t_us={t_us} does not follow last step t_us={self._last_t_us}"
            )
        self._credit_preceding_interval(t_us)
        self._last_t_us = t_us
        self._finished = True

    @property
    def has_unfinished_work(self) -> bool:
        return self.active is not None or len(self.waiting) > 0

    def counts(self, state_rows: int = 0) -> dict[str, int]:
        return {
            "state_rows": state_rows,
            "captures": self.captures_count,
            "guidance_calls": self.guidance_calls_count,
            "attitude_commands": self.attitude_commands_count,
            "starts": self.starts_count,
            "completions": self.completions_count,
            "replacements": self.replacements_count,
        }
