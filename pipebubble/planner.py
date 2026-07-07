"""Memory-budget-aware pipeline schedule planner.

Given a global batch split into N microbatches, a pipeline depth, and a per
device activation-memory budget (measured in microbatch-activation units), the
planner picks the schedule and microbatch grouping that minimizes the pipeline
bubble without exceeding the budget.

The key asymmetry the planner exploits:

    GPipe peak memory  = number of microbatches in a flush
    1F1B  peak memory  = pipeline depth (independent of microbatch count)

So under a tight budget GPipe is forced to process the batch in several small
flushes, each paying a large fixed bubble, while 1F1B streams every microbatch
through a single fill-and-drain and pays the bubble once.
"""

import math

from .schedules import gpipe, one_f_one_b
from .simulator import simulate


def _run_gpipe_batch(num_stages, total_microbatches, group_size, forward_time, backward_time):
    """GPipe on total_microbatches processed in flushes of group_size each.

    Flushes run back to back with a full drain between them, so the total time
    is the number of flushes times one flush makespan. Reported metrics cover
    the whole batch.
    """
    num_flushes = math.ceil(total_microbatches / group_size)
    remainder = total_microbatches - group_size * (num_flushes - 1)

    full = simulate(num_stages, gpipe(num_stages, group_size), forward_time, backward_time)
    total_time = full.makespan * (num_flushes - 1)
    if remainder == group_size:
        total_time += full.makespan
        peak = full.peak_activation_memory
    else:
        tail = simulate(num_stages, gpipe(num_stages, remainder), forward_time, backward_time)
        total_time += tail.makespan
        peak = max(full.peak_activation_memory, tail.peak_activation_memory)

    work = total_microbatches * num_stages * (forward_time + backward_time)
    utilization = work / (num_stages * total_time)
    return {
        "schedule": "gpipe",
        "group_size": group_size,
        "num_flushes": num_flushes,
        "makespan": total_time,
        "utilization": utilization,
        "bubble_fraction": 1.0 - utilization,
        "peak_activation_memory": peak,
    }


def _run_1f1b_batch(num_stages, total_microbatches, forward_time, backward_time):
    res = simulate(
        num_stages, one_f_one_b(num_stages, total_microbatches), forward_time, backward_time
    )
    return {
        "schedule": "1f1b",
        "group_size": total_microbatches,
        "num_flushes": 1,
        "makespan": res.makespan,
        "utilization": res.utilization,
        "bubble_fraction": res.bubble_fraction,
        "peak_activation_memory": res.peak_activation_memory,
    }


def plan(num_stages, total_microbatches, memory_budget, forward_time=1.0, backward_time=2.0):
    """Return the lowest-bubble feasible plan under the memory budget.

    Candidates:
        1f1b  if pipeline depth fits the budget (peak memory is num_stages).
        gpipe with the largest flush group that fits the budget.

    Args:
        num_stages: pipeline depth.
        total_microbatches: microbatches in the global batch.
        memory_budget: activation slots available per device.
        forward_time, backward_time: per pass costs.

    Returns:
        dict with the chosen plan plus the full candidate list under "candidates".
    """
    candidates = []

    if num_stages <= memory_budget:
        candidates.append(
            _run_1f1b_batch(num_stages, total_microbatches, forward_time, backward_time)
        )

    group_size = min(memory_budget, total_microbatches)
    if group_size >= 1:
        candidates.append(
            _run_gpipe_batch(
                num_stages, total_microbatches, group_size, forward_time, backward_time
            )
        )

    if not candidates:
        raise ValueError("memory budget too small to run any schedule")

    feasible = [c for c in candidates if c["peak_activation_memory"] <= memory_budget]
    if not feasible:
        raise ValueError("memory budget too small to run any schedule")

    best = min(feasible, key=lambda c: c["bubble_fraction"])
    return {"chosen": best, "candidates": candidates}
