"""Schedule generators for synchronous pipeline parallelism.

Each generator returns a list of length num_stages. Entry s is the ordered
sequence of tasks that device s runs. The ordering is the only thing that
differs between GPipe and 1F1B; the simulator turns an ordering into exact
timings and memory use.
"""


def gpipe(num_stages, num_microbatches):
    """GPipe schedule: every device runs all forwards, then all backwards.

    Because a device does not start any backward pass until every forward pass
    has completed, the earliest stages must hold all num_microbatches
    activations at once. Peak activation memory therefore grows with the number
    of microbatches, which is the memory problem 1F1B was designed to fix.
    """
    schedules = []
    for s in range(num_stages):
        tasks = [("F", m, s) for m in range(num_microbatches)]
        tasks += [("B", m, s) for m in range(num_microbatches - 1, -1, -1)]
        schedules.append(tasks)
    return schedules


def one_f_one_b(num_stages, num_microbatches):
    """1F1B (PipeDream-Flush) schedule.

    Each stage runs a short warm-up of forward passes, then alternates one
    forward and one backward, then drains its remaining backwards. Stage s keeps
    at most (num_stages - s) microbatches in flight, so peak activation memory is
    bounded by num_stages rather than num_microbatches, at the same pipeline
    bubble as GPipe.
    """
    schedules = []
    for s in range(num_stages):
        warmup = min(num_stages - 1 - s, num_microbatches)
        tasks = []
        next_f = 0
        next_b = 0
        for _ in range(warmup):
            tasks.append(("F", next_f, s))
            next_f += 1
        while next_f < num_microbatches:
            tasks.append(("F", next_f, s))
            tasks.append(("B", next_b, s))
            next_f += 1
            next_b += 1
        while next_b < num_microbatches:
            tasks.append(("B", next_b, s))
            next_b += 1
        schedules.append(tasks)
    return schedules


SCHEDULES = {"gpipe": gpipe, "1f1b": one_f_one_b}
