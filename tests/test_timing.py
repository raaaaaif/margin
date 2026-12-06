"""Gate G03: Deterministic observation worker queue identity, hand fixtures, and event contract."""

from __future__ import annotations

import pytest

from margin.timing import ObservationWorker, QueueOverflowError, TimingInvariantError


def _drive_worker(
    policy: str,
    pauses: tuple[tuple[int, int], ...] = (),
    *,
    dt_us: int = 2000,
    horizon_us: int = 12_000_000,
    record_ctrl: bool = False,
) -> tuple[ObservationWorker, list[tuple[int, int]]]:
    """Drive ObservationWorker over [0, horizon_us) with synthetic state encoding capture time."""
    worker = ObservationWorker(policy=policy, pauses=pauses, dt_us=dt_us, horizon_us=horizon_us)
    guidance_consumed: list[tuple[int, int]] = []
    cur_gid = -1
    cur_gobs = -1
    for k in range(horizon_us // dt_us):
        t_us = k * dt_us
        # Encode t_us distinctly into synthetic (y, vy, z, vz) so payload ownership is testable
        state = (t_us * 1e-6, -t_us * 1e-7, 2.0 + t_us * 1e-8, t_us * 1e-9)
        completed = worker.step_boundary(t_us, state)
        if t_us % 10_000 == 0:
            gid = t_us // 10_000
            cur_gid = gid
            cur_gobs = completed.observation_id
            guidance_consumed.append((t_us, completed.observation_id))
            if record_ctrl:
                worker.record_guidance(
                    t_us=t_us,
                    guidance_id=gid,
                    observation_id=completed.observation_id,
                    desired_roll_rad=0.0,
                    desired_total_thrust_n=11.772,
                )
        if record_ctrl and t_us % 4_000 == 0:
            cid = t_us // 4_000
            worker.record_command(
                t_us=t_us,
                command_id=cid,
                guidance_id=cur_gid,
                observation_id=cur_gobs,
                command_plus_n=2.943,
                command_minus_n=2.943,
                saturated=False,
            )
    worker.finish_horizon(horizon_us)
    return worker, guidance_consumed


def test_no_pause_fifo_and_latest_are_identical() -> None:
    w_latest, g_latest = _drive_worker("latest", pauses=(), record_ctrl=True)
    w_fifo, g_fifo = _drive_worker("fifo", pauses=(), record_ctrl=True)

    assert w_latest.events == w_fifo.events
    assert g_latest == g_fifo
    assert w_latest.counts() == w_fifo.counts()
    assert w_latest.captures_count == 600
    assert w_latest.starts_count == 600
    assert w_latest.completions_count == 600
    assert w_latest.replacements_count == 0
    assert w_latest.guidance_calls_count == 1200
    assert w_latest.attitude_commands_count == 3000
    assert not w_latest.has_unfinished_work
    assert not w_fifo.has_unfinished_work


def test_hand_fixture_1_resume_capture_precedes_dispatch() -> None:
    """Contracts Hand Fixture 1: service 6 ms, captures 0/20/40 ms, pause [0, 40) ms."""
    w_latest, g_latest = _drive_worker("latest", pauses=((0, 40_000),), horizon_us=100_000)
    w_fifo, g_fifo = _drive_worker("fifo", pauses=((0, 40_000),), horizon_us=100_000)

    # Check exact event ordering at t = 40_000: capture(2) precedes replace/start
    latest_at_40 = [e for e in w_latest.events if e["t_us"] == 40_000]
    assert [e["kind"] for e in latest_at_40] == ["capture", "replace", "start"]
    assert latest_at_40[0]["observation_id"] == 2
    assert latest_at_40[1]["old_observation_id"] == 1
    assert latest_at_40[1]["new_observation_id"] == 2
    assert latest_at_40[2]["observation_id"] == 2
    assert latest_at_40[2]["required_service_us"] == 6000

    fifo_at_40 = [e for e in w_fifo.events if e["t_us"] == 40_000]
    assert [e["kind"] for e in fifo_at_40] == ["capture", "start"]
    assert fifo_at_40[0]["observation_id"] == 2
    assert fifo_at_40[1]["observation_id"] == 0

    # Latest: obs 2 ready at 46 ms; replaced obs 0 and 1 NEVER start, ready, or influence guidance
    latest_ready = [(e["t_us"], e["observation_id"]) for e in w_latest.events if e["kind"] == "ready"]
    assert latest_ready[:2] == [(46_000, 2), (66_000, 3)]
    latest_started_ids = {e["observation_id"] for e in w_latest.events if e["kind"] == "start"}
    assert 0 not in latest_started_ids and 1 not in latest_started_ids
    latest_consumed_ids = {obs_id for _, obs_id in g_latest}
    assert 0 not in latest_consumed_ids and 1 not in latest_consumed_ids
    # Guidance at 40 ms still sees bootstrap -1; at 50 ms sees obs 2
    assert dict(g_latest)[40_000] == -1
    assert dict(g_latest)[50_000] == 2

    # FIFO: ready times 46 ms (obs 0), 52 ms (obs 1), 58 ms (obs 2) before 60 ms capture
    fifo_ready = [(e["t_us"], e["observation_id"]) for e in w_fifo.events if e["kind"] == "ready"]
    assert fifo_ready[:4] == [(46_000, 0), (52_000, 1), (58_000, 2), (66_000, 3)]
    assert dict(g_fifo)[40_000] == -1
    assert dict(g_fifo)[50_000] == 0
    assert dict(g_fifo)[60_000] == 2


@pytest.mark.parametrize("dt_us", [2000, 1000])
def test_hand_fixture_2_interrupted_active_job_service_accounting(dt_us: int) -> None:
    """Contracts Hand Fixture 2: sample 0 starts at 0 ms, pause [2, 8) ms -> ready at 12 ms."""
    for policy in ("latest", "fifo"):
        worker, g_consumed = _drive_worker(
            policy, pauses=((2_000, 8_000),), dt_us=dt_us, horizon_us=40_000
        )
        starts = [(e["t_us"], e["observation_id"]) for e in worker.events if e["kind"] == "start"]
        readies = [(e["t_us"], e["observation_id"]) for e in worker.events if e["kind"] == "ready"]
        assert starts[0] == (0, 0)
        assert readies[0] == (12_000, 0)
        # Guidance at 10 ms still sees bootstrap -1 because obs 0 is not ready until 12 ms
        g_map = dict(g_consumed)
        assert g_map[0] == -1
        assert g_map[10_000] == -1
        assert g_map[20_000] == 0


def test_latest_never_cancels_active_job_when_new_captures_arrive() -> None:
    """An active job paused across multiple captures completes undisturbed while waiting slot replaces."""
    # Sample 0 starts at 0 ms, paused [2, 60) ms -> captures 1 (20 ms), 2 (40 ms), 3 (60 ms) arrive.
    # At 60 ms: active job 0 still has 4 ms remaining (completes at 64 ms), waiting slot holds 3.
    worker, _ = _drive_worker("latest", pauses=((2_000, 60_000),), horizon_us=100_000)
    replaces = [
        (e["t_us"], e["old_observation_id"], e["new_observation_id"])
        for e in worker.events
        if e["kind"] == "replace"
    ]
    assert replaces == [(40_000, 1, 2), (60_000, 2, 3)]
    readies = [(e["t_us"], e["observation_id"]) for e in worker.events if e["kind"] == "ready"]
    assert readies[:3] == [(64_000, 0), (70_000, 3), (86_000, 4)]


def test_fifo_overflow_raises_instead_of_dropping() -> None:
    """FIFO waiting capacity is 64; 65th queued capture during pause raises QueueOverflowError."""
    worker = ObservationWorker(
        policy="fifo",
        pauses=((0, 2_000_000),),
        dt_us=2000,
        horizon_us=2_000_000,
        fifo_capacity=64,
    )
    with pytest.raises(QueueOverflowError, match="overflow"):
        for k in range(2_000_000 // 2000):
            worker.step_boundary(k * 2000, (0.0, 0.0, 2.0, 0.0))
    # 64 items were enqueued (0..63); overflow happened on capture 64 at t=1_280_000 us
    assert len(worker.waiting) == 64


def test_terminal_finish_horizon_credits_completion_without_new_releases() -> None:
    """Job finishing at t == horizon_us emits ready at horizon_us with no new capture/start."""
    # Capture 4 at 80 ms, starts at 80 ms, pause [82, 96) ms -> 2 ms before pause, 4 ms after
    # -> finishes at exactly 100 ms == horizon_us.
    worker, _ = _drive_worker("latest", pauses=((82_000, 96_000),), horizon_us=100_000)
    at_horizon = [e for e in worker.events if e["t_us"] == 100_000]
    assert len(at_horizon) == 1
    assert at_horizon[0]["kind"] == "ready"
    assert at_horizon[0]["observation_id"] == 4
    assert not worker.has_unfinished_work
    with pytest.raises(TimingInvariantError):
        worker.step_boundary(100_000, (0.0, 0.0, 2.0, 0.0))


def test_event_stream_exact_fields_and_consecutive_seq() -> None:
    """Verify exact Section 3 field names and strictly consecutive event_seq."""
    worker, _ = _drive_worker("latest", pauses=((3_700_000, 4_200_000),), record_ctrl=True)
    expected_fields = {
        "capture": {"event_seq", "t_us", "kind", "observation_id", "position_m", "velocity_mps"},
        "replace": {"event_seq", "t_us", "kind", "old_observation_id", "new_observation_id"},
        "start": {"event_seq", "t_us", "kind", "observation_id", "required_service_us"},
        "ready": {"event_seq", "t_us", "kind", "observation_id"},
        "guidance": {
            "event_seq",
            "t_us",
            "kind",
            "guidance_id",
            "observation_id",
            "desired_roll_rad",
            "desired_total_thrust_n",
        },
        "command": {
            "event_seq",
            "t_us",
            "kind",
            "command_id",
            "guidance_id",
            "observation_id",
            "command_plus_n",
            "command_minus_n",
            "saturated",
        },
    }
    prev_t = 0
    seen_kinds: set[str] = set()
    for idx, ev in enumerate(worker.events):
        assert ev["event_seq"] == idx
        assert ev["t_us"] >= prev_t
        prev_t = ev["t_us"]
        kind = ev["kind"]
        seen_kinds.add(kind)
        assert set(ev.keys()) == expected_fields[kind]
    assert seen_kinds == set(expected_fields.keys())
