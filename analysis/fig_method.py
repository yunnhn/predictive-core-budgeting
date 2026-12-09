"""Paper Figs. 1 and 2 (method illustrations, no measured data).

    python analysis/fig_method.py

Fig. 1  (a) a core budget of N = 12 split between data workers and computation threads,
        (b) the runtime layout: single-threaded worker processes feed the queue of the main process,
            whose intra-op pool has n_t threads,
        (c) what "data preparation" means for the heavy workload.
Fig. 2  workflow of the calibration (Algorithm 1).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

DATA, COMP, IDLE = "#eb6834", "#2a78d6", "#d9d8d4"
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 6.5,
                     "mathtext.fontset": "stix"})


def box(ax, x, y, w, h, text, fc="white", ec=MUTED, fs=6, color=INK, lw=0.6, rounded=True):
    style = "round,pad=0.01,rounding_size=0.03" if rounded else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color)


def arrow(ax, x0, y0, x1, y1, lw=0.7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=lw, color=MUTED,
                                 shrinkA=0, shrinkB=0))


def fig1(out):
    fig = plt.figure(figsize=(3.25, 3.7))
    # (a) core budget
    ax = fig.add_axes([0.02, 0.71, 0.96, 0.28]); ax.set_xlim(0, 12.6); ax.set_ylim(-0.15, 3.2); ax.axis("off")
    ax.text(0, 3.0, "(a) Core budget, $N$ = 12 physical cores, split $n_p$ = 2, $n_t$ = 10", fontsize=7.2, va="top")
    for i in range(12):
        fc = DATA if i < 2 else COMP
        ax.add_patch(Rectangle((0.15 + i * 1.03, 0.9), 0.9, 0.9, fc=fc, ec="white", lw=0.8))
        ax.text(0.6 + i * 1.03, 1.35, f"{i + 1}", ha="center", va="center", fontsize=7, color="white")
    ax.annotate("", xy=(0.15, 0.6), xytext=(0.15 + 2 * 1.03 - 0.13, 0.6),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color=MUTED))
    ax.text(0.15, 0.05, "$n_p$ data workers", ha="left", fontsize=7, color=DATA)
    ax.annotate("", xy=(0.15 + 2 * 1.03, 0.6), xytext=(0.15 + 12 * 1.03 - 0.13, 0.6),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color=MUTED))
    ax.text(0.15 + 7 * 1.03 - 0.07, 0.05, "$n_t$ computation threads", ha="center", fontsize=7, color=COMP)
    ax.text(12.5, 2.3, "$n_p + n_t = N$: a core given to data\npreparation is taken from computation",
            ha="right", va="center", fontsize=7, color=MUTED)

    # (b) runtime layout
    ax = fig.add_axes([0.02, 0.30, 0.96, 0.39]); ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
    ax.text(0, 5.1, "(b) Runtime layout of one training job", fontsize=7.2, va="top")
    ys = [3.55, 2.65, 1.75, 0.6]
    labels = ["worker 1", "worker 2", "worker 3", f"worker $n_p$"]
    for y, lab in zip(ys, labels):
        box(ax, 0.02, y - 0.06, 2.9, 0.8, f"{lab} (1 thread)\nload, transform, batch", fc="#fbe1d6", ec=DATA, fs=6.8)
        arrow(ax, 2.95, y + 0.34, 3.55, 2.35)
    ax.text(1.35, 1.52, "...", ha="center", va="center", fontsize=6, color=DATA, rotation=90)
    box(ax, 3.6, 1.8, 1.4, 1.1, "batch\nqueue", fc="white", ec=MUTED, fs=7)
    arrow(ax, 5.05, 2.35, 5.75, 2.35)
    ax.add_patch(FancyBboxPatch((5.8, 0.45), 4.1, 3.85, boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc="#dbe8f8", ec=COMP, lw=0.7))
    ax.text(7.85, 4.0, "main process", ha="center", fontsize=7.2, color=INK)
    box(ax, 6.05, 2.75, 3.6, 0.85, "training step: forward,\nbackward, weight update", fc="white", ec=COMP, fs=7)
    for k in range(6):
        ax.add_patch(Rectangle((6.1 + k * 0.6, 2.1), 0.45, 0.5, fc=COMP, ec="white", lw=0.6))
    ax.text(7.85, 1.72, "intra-op pool of $n_t$ threads", ha="center", fontsize=7, color=COMP)
    ax.text(7.85, 0.95, "with $n_p$ = 0 the main process\nalso prepares each batch", ha="center",
            fontsize=7, color=MUTED)

    # (c) data preparation, heavy workload
    ax = fig.add_axes([0.02, 0.01, 0.96, 0.27]); ax.set_xlim(0, 10); ax.set_ylim(0, 3.0); ax.axis("off")
    ax.text(0, 2.95, "(c) Data preparation of one image (heavy workload)", fontsize=7.2, va="top")
    steps = ["read\nJPEG", "decode\n(Pillow)", "rotate\n±15°", "random\ncrop 112", "color\njitter", "Gaussian\nblur",
             "normalize,\n3 channels"]
    w, gap = 1.25, 0.18
    for i, s in enumerate(steps):
        x = 0.05 + i * (w + gap)
        box(ax, x, 0.95, w, 1.1, s, fc="#fbe1d6", ec=DATA, fs=6.6)
        if i:
            arrow(ax, x - gap, 1.475, x, 1.475, lw=0.6)
    ax.text(5.0, 0.35, "light workload: 28 × 28 image in memory → tensor, normalize",
            ha="center", fontsize=7, color=MUTED)
    fig.savefig(out, dpi=600)
    fig.savefig(out.rsplit(".", 1)[0] + ".pdf")


def fig2(out):
    fig = plt.figure(figsize=(3.25, 2.8))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 8.3); ax.axis("off")
    rows = [
        (7.0, "Lines 3–4. Isolated probes: data $P(n)$ without the\nmodel, computation $T(n)$ on cached batches",
         "#f2f1ee"),
        (5.65, "Line 5. Fit a USL curve to each, Eq. (2);\npredict every split $\\hat{R}_{iso}(n_p) = \\min(\\hat{P}, \\hat{T})$, Eq. (3)",
         "#f2f1ee"),
        (4.3, "Line 6. Candidate set $C$ = top 3 by $\\hat{R}_{iso}$\n$\\cup$ coarse grid $\\{0, \\lceil N/4\\rceil, \\lceil N/2\\rceil, \\lceil 3N/4\\rceil\\}$", "#dbe8f8"),
        (2.95, "Line 7. Concurrent probes of $C$ on the real job;\nthen the two neighbors of the best split", "#dbe8f8"),
        (1.6, "Line 8. Select the split with the highest $R_{obs}$;\nrecord $\\eta = R_{obs} / \\hat{R}_{iso}$, Eq. (4)", "#dbe8f8"),
    ]
    for y, t, fc in rows:
        box(ax, 0.1, y, 7.25, 1.1, t, fc=fc, ec=MUTED, fs=6.8)
    for (y0, _, _), (y1, _, _) in zip(rows, rows[1:]):
        arrow(ax, 3.7, y0, 3.7, y1 + 1.1)
    ax.annotate("", xy=(7.55, 5.65), xytext=(7.55, 8.1), arrowprops=dict(arrowstyle="-", lw=0.6, color=MUTED))
    ax.text(7.75, 6.85, "predict\n(no\ntraining)", fontsize=7, color=MUTED, va="center")
    ax.annotate("", xy=(7.55, 1.6), xytext=(7.55, 5.3), arrowprops=dict(arrowstyle="-", lw=0.6, color=COMP))
    ax.text(7.75, 3.45, "verify\n(real\njob)", fontsize=7, color=COMP, va="center")
    ax.text(5.0, 0.75, "Output: split ($n_p$*, $N - n_p$*) and calibration time $t_{cal}$", ha="center",
            fontsize=7, color=INK)
    ax.text(5.0, 0.2, "If $N \\leq 4$, line 2 probes every split; line 8 then selects.",
            ha="center", fontsize=7, color=MUTED)
    fig.savefig(out, dpi=600)
    fig.savefig(out.rsplit(".", 1)[0] + ".pdf")


if __name__ == "__main__":
    os.makedirs("results/figures", exist_ok=True)
    fig1("results/figures/fig1_core_budget.png")
    fig2("results/figures/fig2_calibration.png")
    print("saved results/figures/fig1_core_budget.png and fig2_calibration.png")
