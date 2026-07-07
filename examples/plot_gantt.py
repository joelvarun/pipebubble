"""Render GPipe and 1F1B schedules as Gantt charts.

Uses a small pipeline (4 stages, 8 microbatches) so the fill and drain phases
are legible. The gaps between colored blocks on each row are the pipeline
bubble. Run this to regenerate docs/schedule_gantt.png.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipebubble.schedules import gpipe, one_f_one_b
from pipebubble.simulator import simulate

P = 4
M = 8
FORWARD_TIME = 1.0
BACKWARD_TIME = 2.0
DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")


def _draw(ax, schedules, result, title):
    cmap = plt.get_cmap("viridis")
    for s in range(P):
        for task in schedules[s]:
            kind, m, _ = task
            start = result.start[task]
            dur = FORWARD_TIME if kind == "F" else BACKWARD_TIME
            color = cmap(m / max(1, M - 1))
            ax.broken_barh(
                [(start, dur)],
                (P - 1 - s - 0.4, 0.8),
                facecolors=color,
                edgecolors="white",
                linewidth=0.6,
                hatch="//" if kind == "B" else None,
            )
            ax.text(
                start + dur / 2,
                P - 1 - s,
                f"{kind}{m}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white",
            )
    ax.set_yticks(range(P))
    ax.set_yticklabels([f"stage {P - 1 - i}" for i in range(P)])
    ax.set_xlabel("time")
    ax.set_xlim(0, result.makespan)
    ax.set_title(
        f"{title}   bubble {result.bubble_fraction * 100:.1f} percent, "
        f"peak mem {result.peak_activation_memory} slots"
    )


def run():
    os.makedirs(DOCS, exist_ok=True)
    g_sched = gpipe(P, M)
    f_sched = one_f_one_b(P, M)
    g_res = simulate(P, g_sched, FORWARD_TIME, BACKWARD_TIME)
    f_res = simulate(P, f_sched, FORWARD_TIME, BACKWARD_TIME)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    _draw(axes[0], g_sched, g_res, "GPipe: all forwards then all backwards")
    _draw(axes[1], f_sched, f_res, "1F1B: interleaved, same bubble at bounded memory")
    fig.suptitle(
        "Solid blocks are forward passes, hatched blocks are backward passes. "
        "Color is microbatch index. Gaps are pipeline bubble.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(DOCS, "schedule_gantt.png")
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    print(f"GPipe peak memory {g_res.peak_activation_memory}, 1F1B peak memory {f_res.peak_activation_memory}")


if __name__ == "__main__":
    run()
