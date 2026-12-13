"""Heap-based renewal queue with an arrival cohort and a fixed observation window."""

import heapq
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .distributions import positive, sampler


@dataclass(frozen=True)
class Scenario:
    horizon: float
    warmup: float
    servers: int
    policy: str
    sla: float = 8.0
    assignment: str = "round_robin"
    priority_probability: float = 0.3
    capacity: int | None = None

    def __post_init__(self):
        positive(self.horizon, self.sla)
        if not 0 <= self.warmup < self.horizon:
            raise ValueError("Expected 0 <= warmup < horizon.")
        if type(self.servers) is not int or self.servers < 1:
            raise ValueError("Server count must be a positive integer.")
        if self.policy not in ("A", "B", "C", "D") or self.assignment not in (
            "round_robin",
            "random",
        ):
            raise ValueError("Unknown policy or assignment.")
        if not 0 <= self.priority_probability <= 1:
            raise ValueError("Invalid high-priority probability.")
        if self.capacity is not None and (
            type(self.capacity) is not int or self.capacity < self.servers
        ):
            raise ValueError("Total capacity must accommodate all servers.")


@dataclass(slots=True)
class Job:
    number: int
    arrival: float
    work: float
    high: bool
    start: float = 0.0


@dataclass
class Result:
    metrics: dict
    classes: dict
    responses: np.ndarray
    trace: list
    trajectory: list


def performance(response, wait, threshold):
    p95, p99 = np.quantile(response, [0.95, 0.99])
    return {
        "mean_wait": wait.mean(),
        "mean_response": response.mean(),
        "p95": p95,
        "p99": p99,
        "violation": np.mean(response > threshold),
    }


def simulate(cfg, arrival, service, rng, **kwargs):
    return run(
        cfg,
        sampler(arrival, lambda: rng.u("interarrival")),
        sampler(service, lambda: rng.u("service")),
        lambda: rng.u("routing"),
        **kwargs,
    )


def run(cfg, interarrival, service, routing, *, trace_limit=0, record=False):
    """Use a departure heap and one pending renewal. Simultaneous departures win ties."""
    lines = {"A": 1, "D": 2}.get(cfg.policy, cfg.servers)
    queues = [deque() for _ in range(lines)]
    busy = [False] * cfg.servers
    departures = []
    observed, trace = [], []
    trajectory = [(0.0, 0)] if record else []
    t = area_q = area_busy = 0.0
    arrivals = losses = queued = number = assigned = 0
    total_response = 0.0
    completed = 0
    outstanding = 0
    end = cfg.horizon
    shared = cfg.policy in ("A", "D")
    priority = cfg.policy == "D"

    def next_time(duration):
        value = t + duration
        if not t < value < math.inf:
            raise ValueError(
                "Event durations must advance the clock by a finite amount."
            )
        return value

    def dispatch(job, sid):
        job.start = t
        busy[sid] = True
        heapq.heappush(departures, (next_time(job.work), sid, job))

    def advance(stop):
        nonlocal t, area_q, area_busy
        dt = max(0.0, min(stop, end) - max(t, cfg.warmup))
        area_q += dt * queued
        area_busy += dt * len(departures)
        t = stop

    arrival = next_time(interarrival())
    while arrival < end or outstanding:
        started = None
        if departures and departures[0][0] <= arrival:
            advance(departures[0][0])
            _, sid, job = heapq.heappop(departures)
            event = "departure"
            busy[sid] = False
            if job.arrival < end:
                outstanding -= 1
                completed += 1
                total_response += t - job.arrival
                if job.arrival >= cfg.warmup:
                    wait = job.start - job.arrival
                    response = t - job.arrival
                    observed.append((job.number, response, wait, job.high))
            line = queues[0] if shared else queues[sid]
            if priority and not line:
                line = queues[1]
            if line:
                next_job = line.popleft()
                queued -= 1
                dispatch(next_job, sid)
                started = next_job.number
        else:
            advance(arrival)
            number += 1
            event = "arrival"
            measured = cfg.warmup <= t < end
            arrivals += int(measured)
            # Draw per offered job, including losses, to keep policies paired.
            work = service()
            if not 0 < work < math.inf:
                raise ValueError("Invalid service duration.")
            high = priority and routing() < cfg.priority_probability
            job = Job(number, t, work, high)
            sid = None
            if cfg.capacity is not None and queued + len(departures) >= cfg.capacity:
                losses += int(measured)
                event = "blocked"
            else:
                outstanding += int(t < end)
                if shared:
                    if len(departures) < cfg.servers:
                        sid = busy.index(False)
                    line = queues[int(priority and not high)]
                else:
                    if cfg.policy == "C":
                        sid = min(
                            range(cfg.servers), key=lambda j: len(queues[j]) + busy[j]
                        )
                    elif cfg.assignment == "random":
                        sid = int(routing() * cfg.servers)
                    else:
                        sid = assigned % cfg.servers
                        assigned += 1
                    line = queues[sid]
                if sid is not None and not busy[sid]:
                    dispatch(job, sid)
                    started = number
                else:
                    line.append(job)
                    queued += 1
            # Later high-priority jobs may overtake measured low-priority jobs.
            arrival = next_time(interarrival())
            if not priority and arrival >= end:
                arrival = math.inf

        if len(trace) < trace_limit:
            trace.append(
                {
                    "index": len(trace) + 1,
                    "time": t,
                    "event": event,
                    "request": job.number,
                    "server": sid,
                    "started": started,
                    "queues": "|".join(str(len(q)) for q in queues),
                    "servers": "|".join(str(int(b)) for b in busy),
                    "waiting": queued,
                    "in_system": queued + len(departures),
                }
            )
        if record and t < end and trajectory[-1][1] != queued:
            trajectory.append((t, queued))

    if t < end:
        advance(end)
    if record:
        trajectory.append((end, trajectory[-1][1]))
    if len(observed) != arrivals - losses:
        raise RuntimeError("Cohort flow imbalance.")
    if not observed:
        raise ValueError("No admitted jobs in the observation window.")
    # Completions can be reordered, even for pooled FCFS with parallel servers.
    _, response, wait, high = np.array(sorted(observed)).T
    duration = end - cfg.warmup
    metrics = dict(
        arrivals=arrivals,
        lost=losses,
        completed=len(observed),
        loss_rate=losses / arrivals,
        mean_queue=area_q / duration,
        mean_system=(area_q + area_busy) / duration,
        utilization=area_busy / (cfg.servers * duration),
        untrimmed=total_response / completed,
        **performance(response, wait, cfg.sla),
    )
    classes = {}
    if priority:
        for name, mask in (("high", high == 1), ("low", high == 0)):
            if mask.any():
                classes[name] = dict(
                    count=int(mask.sum()),
                    **performance(response[mask], wait[mask], cfg.sla),
                )
    return Result(metrics, classes, response, trace, trajectory)
