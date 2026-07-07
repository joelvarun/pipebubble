"""Validation tests: the simulator must match known closed-form results.

These are the honesty checks. If the discrete-event simulator did not agree
with the analytic pipeline-bubble formula and the analytic peak-memory bounds,
the reported before/after numbers could not be trusted.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipebubble.schedules import gpipe, one_f_one_b
from pipebubble.simulator import simulate


def closed_form_bubble(num_stages, num_microbatches):
    # For equal forward and backward cost, the ideal pipeline bubble fraction is
    # (P - 1) / (M + P - 1). This is the standard GPipe / 1F1B result.
    return (num_stages - 1) / (num_microbatches + num_stages - 1)


def test_gpipe_bubble_matches_closed_form():
    for P in (2, 4, 8):
        for M in (4, 8, 16, 32):
            res = simulate(P, gpipe(P, M), forward_time=1.0, backward_time=1.0)
            expected = closed_form_bubble(P, M)
            assert abs(res.bubble_fraction - expected) < 1e-9, (P, M, res.bubble_fraction, expected)


def test_1f1b_bubble_matches_gpipe():
    # 1F1B has the same steady-state bubble as GPipe at equal pass cost.
    for P in (2, 4, 8):
        for M in (4, 8, 16, 32):
            g = simulate(P, gpipe(P, M), forward_time=1.0, backward_time=1.0)
            f = simulate(P, one_f_one_b(P, M), forward_time=1.0, backward_time=1.0)
            assert abs(g.bubble_fraction - f.bubble_fraction) < 1e-9, (P, M)
            assert abs(g.makespan - f.makespan) < 1e-9, (P, M)


def test_gpipe_peak_memory_is_microbatch_count():
    # GPipe holds every microbatch activation at the first stage.
    for P in (2, 4, 8):
        for M in (4, 8, 16):
            res = simulate(P, gpipe(P, M), forward_time=1.0, backward_time=2.0)
            assert res.peak_activation_memory == M, (P, M, res.peak_activation_memory)


def test_1f1b_peak_memory_is_bounded_by_depth():
    # 1F1B holds at most P activations regardless of microbatch count.
    for P in (2, 4, 8):
        for M in (4, 8, 16, 32, 64):
            res = simulate(P, one_f_one_b(P, M), forward_time=1.0, backward_time=2.0)
            assert res.peak_activation_memory == min(M, P), (P, M, res.peak_activation_memory)


def test_backward_costlier_still_consistent():
    # With backward twice forward, utilization must stay in (0, 1] and 1F1B must
    # not use more memory than GPipe.
    P, M = 8, 32
    g = simulate(P, gpipe(P, M), forward_time=1.0, backward_time=2.0)
    f = simulate(P, one_f_one_b(P, M), forward_time=1.0, backward_time=2.0)
    assert 0.0 < g.utilization <= 1.0
    assert 0.0 < f.utilization <= 1.0
    assert f.peak_activation_memory <= g.peak_activation_memory


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"\n{len(tests)} tests passed")


if __name__ == "__main__":
    _run_all()
