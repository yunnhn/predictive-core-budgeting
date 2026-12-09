"""Per-CPU figures for the paper.

    python analysis/fig_percpu.py

fig_e1_percpu.png : E1 throughput of every split, normalized to the best split of the same
                    laptop and cell (X / X*), against the share of cores given to data workers
                    (n_p / N), with +-1 SD bands. One line per laptop, one panel per workload x model.
fig_regret_percpu.png : per-cell regret of the PyTorch default, prediction only (ablation (a)), PCB
                    and the short sweep, one line per cell, one panel per laptop.

Reads results/processed/e1_splits.csv, rq1_summary.csv, e2_methods.csv and e3a_ablation.csv
(from analysis/stats.py).
"""
import argparse
import csv
import os

import numpy as np

CPUS = [  # machine, label, color (fixed categorical order), marker
    ("laptop-nandana", "P: i5-12500H, N = 12", "#0072B2", "o"),
    ("laptop-Azra", "A: i5-1235U, N = 10", "#D55E00", "s"),
    ("laptop-farras", "F: Ryzen 7 7840HS, N = 8", "#009E73", "^"),
    ("laptop-kasih", "K: i7-1355U, N = 10", "#CC79A7", "D"),
]
CELLS = [("L", "resnet18", "Light, ResNet-18"), ("L", "mobilenet_v2", "Light, MobileNetV2"),
         ("H", "resnet18", "Heavy, ResNet-18"), ("H", "mobilenet_v2", "Heavy, MobileNetV2")]
METHODS = [("pcb", "PCB", "#1b64be"), ("short_sweep", "Short sweep", "#9dc8f7"),
           ("default", "PyTorch default", "#9c9c9c")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"


def style(plt):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 7, "mathtext.fontset": "stix", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.linewidth": 0.6})


def clean(ax):
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.tick_params(labelsize=6, length=2, width=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=600)
    fig.savefig(out.rsplit(".", 1)[0] + ".pdf")
    print(f"saved {out}")


def fig_e1(plt, d, outdir):
    rows = list(csv.DictReader(open(os.path.join(d, "e1_splits.csv"), encoding="utf-8")))
    n_of = {r["machine"]: int(r["N"]) for r in csv.DictReader(open(os.path.join(d, "rq1_summary.csv"), encoding="utf-8"))}
    fig, axes = plt.subplots(2, 2, figsize=(3.25, 2.75), sharex=True, sharey=True)
    for ax, (w, mo, title) in zip(axes.flat, CELLS):
        for m, lab, col, mk in CPUS:
            rs = sorted((r for r in rows if r["machine"] == m and r["workload"] == w and r["model"] == mo),
                        key=lambda r: int(r["n_p"]))
            if not rs:
                continue
            best = max(float(r["X_mean"]) for r in rs)
            xx = [int(r["n_p"]) / n_of[m] for r in rs]
            yy = np.array([float(r["X_mean"]) / best for r in rs])
            sd = np.array([float(r["X_sd"]) / best for r in rs])
            ax.fill_between(xx, yy - sd, np.minimum(yy + sd, 1.6), color=col, alpha=0.15, lw=0, zorder=2)
            ax.plot(xx, yy, color=col, marker=mk, ms=2.4, lw=1.0, label=lab, zorder=3)
        ax.set_title(title, fontsize=6.8, color=INK, pad=2)
        ax.set_ylim(0, 1.3)
        ax.set_xlim(-0.03, 0.95)
        clean(ax)
    for ax in axes[1]:
        ax.set_xlabel("share of cores for data workers $n_p/N$", fontsize=6.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("$X / X^*$", fontsize=6.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=5.8, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.1, 1, 1), h_pad=0.4, w_pad=0.6)
    save(fig, os.path.join(outdir, "fig_e1_percpu.png"))


def fig_regret(plt, d, outdir):
    """Per-cell regret of the default, prediction only (ablation a), PCB and the sweep, one panel per laptop."""
    e2 = list(csv.DictReader(open(os.path.join(d, "e2_methods.csv"), encoding="utf-8")))
    ab = list(csv.DictReader(open(os.path.join(d, "e3a_ablation.csv"), encoding="utf-8")))
    cols = [("default", "Default"), ("a", "Pred. only"), ("pcb", "PCB"), ("short_sweep", "Sweep")]
    fig, axes = plt.subplots(1, 4, figsize=(3.25, 1.75), sharey=True)
    for ax, (m, lab, col, mk) in zip(axes, CPUS):
        for w, mo, _ in CELLS:
            v = []
            for meth, _ in cols:
                if meth == "a":
                    xs = [float(r["regret_pct"]) for r in ab if r["machine"] == m and r["workload"] == w
                          and r["model"] == mo and r["variant"] == "isolated_only"]
                    v.append(sum(xs) / len(xs))
                else:
                    v.append(next(float(r["regret_pct"]) for r in e2 if r["machine"] == m and r["workload"] == w
                                  and r["model"] == mo and r["method"] == meth))
            ax.plot(range(4), v, color=col, lw=0.7, alpha=0.8, marker=mk, ms=2.4, zorder=3)
        ax.set_title(lab.split(",")[0], fontsize=6.5, color=INK, pad=2)
        ax.set_xticks(range(4))
        ax.set_xticklabels([c[1] for c in cols], fontsize=5.2, rotation=90)
        ax.set_xlim(-0.4, 3.4)
        ax.set_ylim(-1, 50)
        clean(ax)
    axes[0].set_ylabel("regret (%)", fontsize=6.5)
    fig.tight_layout(w_pad=0.3)
    save(fig, os.path.join(outdir, "fig_regret_percpu.png"))


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="results/processed")
    ap.add_argument("--outdir", default="results/figures")
    a = ap.parse_args()
    style(plt)
    fig_e1(plt, a.processed, a.outdir)
    fig_regret(plt, a.processed, a.outdir)


if __name__ == "__main__":
    main()
