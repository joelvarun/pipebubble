"""Benchmark: pipeline utilization at a fixed activation-memory budget.

Scenario: a global batch is split into 64 microbatches across an 8 stage
pipeline. Each device has room for 8 activation slots. GPipe cannot hold more
than 8 microbatches at once, so it must process the batch in eight separate
fill-and-drain flushes, paying the pipeline bubble every time. 1F1B holds at
most 8 activations no matter how many microbatches stream through, so it runs
all 64 in a single flush and pays the bubble once.

All numbers printed and plotted here come from running the schedules through the
discrete-event simulator. Run this script to regenerate docs/before_after.png.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipebubble.planner import _run_1f1b_batch, _run_gpipe_batch, plan

NUM_STAGES = 8
TOTAL_MICROBATCHES = 64
MEMORY_BUDGET = 8
FORWARD_TIME = 1.0
BACKWARD_TIME = 2.0

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")


def run():
    baseline = _run_gpipe_batch(
        NUM_STAGES, TOTAL_MICROBATCHES, MEMORY_BUDGET, FORWARD_TIME, BACKWARD_TIME
    )
    improved = _run_1f1b_batch(NUM_STAGES, TOTAL_MICROBATCHES, FORWARD_TIME, BACKWARD_TIME)
    chosen = plan(
        NUM_STAGES, TOTAL_MICROBATCHES, MEMORY_BUDGET, FORWARD_TIME, BACKWARD_TIME
    )["chosen"]

    print("Pipeline utilization under a fixed activation-memory budget")
    print("-" * 62)
    print(f"stages (P)              : {NUM_STAGES}")
    print(f"microbatches (N)        : {TOTAL_MICROBATCHES}")
    print(f"memory budget per device: {MEMORY_BUDGET} activation slots")
    print(f"forward / backward cost : {FORWARD_TIME} / {BACKWARD_TIME}")
    print()
    for name, r in (("GPipe (baseline)", baseline), ("1F1B (planner)", improved)):
        print(f"{name}")
        print(f"    flushes            : {r['num_flushes']}")
        print(f"    peak activation mem: {r['peak_activation_memory']} slots")
        print(f"    makespan           : {r['makespan']:.1f}")
        print(f"    pipeline bubble    : {r['bubble_fraction'] * 100:.1f} %")
        print(f"    utilization        : {r['utilization'] * 100:.1f} %")
        print()

    speedup = baseline["makespan"] / improved["makespan"]
    print(f"planner chose          : {chosen['schedule']}")
    print(f"utilization            : {baseline['utilization'] * 100:.1f} % -> "
          f"{improved['utilization'] * 100:.1f} %")
    print(f"bubble                 : {baseline['bubble_fraction'] * 100:.1f} % -> "
          f"{improved['bubble_fraction'] * 100:.1f} %")
    print(f"wall-clock speedup     : {speedup:.2f}x at equal memory budget")

    _plot(baseline, improved)
    return baseline, improved


def _plot(baseline, improved):
    os.makedirs(DOCS, exist_ok=True)
    labels = ["GPipe\n(baseline)", "1F1B\n(planner)"]
    util = [baseline["utilization"] * 100, improved["utilization"] * 100]
    bubble = [baseline["bubble_fraction"] * 100, improved["bubble_fraction"] * 100]
    mem = [baseline["peak_activation_memory"], improved["peak_activation_memory"]]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    color_before = "#b0413e"
    color_after = "#2f7d4f"
    colors = [color_before, color_after]

    ax = axes[0]
    bars = ax.bar(labels, util, color=colors, width=0.6)
    ax.set_ylabel("Pipeline utilization (percent)")
    ax.set_title("Compute utilization at fixed memory budget")
    ax.set_ylim(0, 100)
    for b, v in zip(bars, util):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=11)

    ax = axes[1]
    bars = ax.bar(labels, bubble, color=colors, width=0.6)
    ax.set_ylabel("Pipeline bubble (percent idle)")
    ax.set_title("Idle time: lower is better")
    ax.set_ylim(0, max(bubble) * 1.25)
    for b, v in zip(bars, bubble):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=11)

    ax = axes[2]
    bars = ax.bar(labels, mem, color=colors, width=0.6)
    ax.axhline(MEMORY_BUDGET, color="#555555", linestyle="--", linewidth=1)
    ax.text(1.4, MEMORY_BUDGET + 0.15, "budget", ha="right", va="bottom", fontsize=9, color="#555555")
    ax.set_ylabel("Peak activation memory (slots)")
    ax.set_title("Memory stays within budget for both")
    ax.set_ylim(0, MEMORY_BUDGET * 1.35)
    for b, v in zip(bars, mem):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v}", ha="center", fontsize=11)

    fig.suptitle(
        f"pipebubble: 8 stage pipeline, 64 microbatches, {MEMORY_BUDGET} slot memory budget",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(DOCS, "before_after.png")
    fig.savefig(out, dpi=130)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    run()
