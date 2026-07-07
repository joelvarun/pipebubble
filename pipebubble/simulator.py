"""Discrete-event simulator for synchronous pipeline-parallel training.

The simulator takes a per-device ordered list of tasks and resolves it against
the pipeline data dependencies and the one-task-at-a-time device constraint. It
reports the exact makespan, per-device busy time, pipeline bubble fraction, and
peak activation memory. Nothing here is estimated: every reported number is the
result of running the schedule to completion.

Task encoding
    A task is a tuple (kind, m, s):
        kind : "F" for a forward pass, "B" for a backward pass
        m    : microbatch index
        s    : pipeline stage / device index

Dependencies
    F(m, s) needs F(m, s - 1)              forward flows from stage 0 upward
    B(m, s) needs B(m, s + 1) and F(m, s)  backward flows from the last stage down
"""

from dataclasses import dataclass


@dataclass
class SimResult:
    makespan: float
    busy_per_device: list
    bubble_fraction: float
    utilization: float
    peak_activation_memory: int
    start: dict
    finish: dict

    @property
    def peak_memory_per_device(self):
        return self._peak_per_device

    def with_peak_per_device(self, values):
        self._peak_per_device = values
        return self


def _deps(task, num_stages):
    kind, m, s = task
    if kind == "F":
        if s > 0:
            return [("F", m, s - 1)]
        return []
    deps = [("F", m, s)]
    if s < num_stages - 1:
        deps.append(("B", m, s + 1))
    return deps


def simulate(num_stages, schedules, forward_time=1.0, backward_time=2.0):
    """Run a pipeline schedule and return exact timing and memory metrics.

    Args:
        num_stages: number of pipeline stages (devices).
        schedules: list of length num_stages. schedules[s] is the ordered list
            of tasks device s executes, in the order it executes them.
        forward_time: wall-clock cost of one forward pass.
        backward_time: wall-clock cost of one backward pass.

    Returns:
        SimResult with makespan, per-device busy time, bubble fraction,
        utilization, and peak activation memory (in microbatch-activation units).
    """
    duration = {"F": forward_time, "B": backward_time}
    finish = {}
    start = {}
    pointer = [0] * num_stages
    device_clock = [0.0] * num_stages
    total_tasks = sum(len(s) for s in schedules)

    scheduled = 0
    while scheduled < total_tasks:
        progressed = False
        for d in range(num_stages):
            if pointer[d] >= len(schedules[d]):
                continue
            task = schedules[d][pointer[d]]
            deps = _deps(task, num_stages)
            if any(dep not in finish for dep in deps):
                continue
            ready = device_clock[d]
            for dep in deps:
                if finish[dep] > ready:
                    ready = finish[dep]
            kind = task[0]
            start[task] = ready
            finish[task] = ready + duration[kind]
            device_clock[d] = finish[task]
            pointer[d] += 1
            scheduled += 1
            progressed = True
        if not progressed:
            raise RuntimeError(
                "schedule deadlocked: a device is blocked on a task whose "
                "dependencies never complete (invalid task ordering)"
            )

    makespan = max(device_clock) if device_clock else 0.0
    busy = []
    for d in range(num_stages):
        busy.append(sum(duration[t[0]] for t in schedules[d]))
    utilization = sum(busy) / (num_stages * makespan) if makespan > 0 else 0.0
    bubble = 1.0 - utilization

    peak_per_device = _peak_activation_memory(num_stages, schedules, start, finish)
    peak = max(peak_per_device) if peak_per_device else 0

    result = SimResult(
        makespan=makespan,
        busy_per_device=busy,
        bubble_fraction=bubble,
        utilization=utilization,
        peak_activation_memory=peak,
        start=start,
        finish=finish,
    )
    return result.with_peak_per_device(peak_per_device)


def _peak_activation_memory(num_stages, schedules, start, finish):
    """Peak count of live activations held per device.

    Stage s holds the activation for microbatch m from the moment F(m, s)
    finishes until B(m, s) starts, because the backward pass consumes it. The
    peak is the maximum number of such intervals that overlap in time.
    """
    peaks = []
    for s in range(num_stages):
        intervals = []
        microbatches = {t[1] for t in schedules[s] if t[0] == "F"}
        for m in microbatches:
            f_task = ("F", m, s)
            b_task = ("B", m, s)
            if f_task in finish and b_task in start:
                intervals.append((finish[f_task], start[b_task]))
        events = []
        for lo, hi in intervals:
            events.append((lo, 1))
            events.append((hi, -1))
        # Release (-1) before acquire (+1) at the same instant: the backward
        # frees its input before the paired forward stores a new one.
        events.sort(key=lambda e: (e[0], e[1]))
        live = 0
        peak = 0
        for _, delta in events:
            live += delta
            if live > peak:
                peak = live
        peaks.append(peak)
    return peaks
