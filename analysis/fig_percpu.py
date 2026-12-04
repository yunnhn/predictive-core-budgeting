"""Per-CPU figures for the paper.

    python analysis/fig_percpu.py

fig_e1_percpu.png : E1 throughput of every split, normalized to the best split of the same
                    laptop and cell (X / X*), against the share of cores given to data workers
                    (n_p / N). One line per laptop, one panel per workload x model.
fig_regret_percpu.png : mean regret over the four cells of each laptop for PCB, the short
                    sweep and the PyTorch default (bars), with the individual cells as dots.

Reads results/processed/e1_splits.csv, rq1_summary.csv and e2_methods.csv (from analysis/stats.py).
"""
import argparse
import csv
import os

CPUS = [  # machine, label, color (fixed categorical order), marker
    ("laptop-nandana", "P: i5-12500H, N = 12", "#257de0", "o"),
    ("laptop-Azra", "A: i5-1235U, N = 10", "#f47230", "s"),
    ("laptop-farras", "F: Ryzen 7 7840HS, N = 8", "#00b894", "^"),
    ("laptop-kasih", "K: i7-1355U, N = 10", "#f2a600", "D"),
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
            ax.plot([int(r["n_p"]) / n_of[m] for r in rs], [float(r["X_mean"]) / best for r in rs], color=col,
                    marker=mk, ms=2.4, lw=1.0, label=lab, zorder=3)
        ax.set_title(title, fontsize=6.8, color=INK, pad=2)
        ax.set_ylim(0, 1.05)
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
    rows = [r for r in csv.DictReader(open(os.path.join(d, "e2_methods.csv"), encoding="utf-8"))]
    fig, ax = plt.subplots(figsize=(3.25, 1.7))
    width = 0.26
    for j, (meth, lab, col) in enumerate(METHODS):
        for i, (m, *_rest) in enumerate(CPUS):
            v = [float(r["regret_pct"]) for r in rows if r["machine"] == m and r["method"] == meth]
            x = i + (j - 1) * width
            mean = sum(v) / len(v)
            ax.bar(x, mean, width=width - 0.03, color=col, label=lab if i == 0 else None, zorder=2)
            if meth != "short_sweep":  # selective direct labels: PCB and default means only
                ax.text(x, max(v) + 1.2, f"{mean:.1f}", ha="center", va="bottom", fontsize=5.3, color=INK)
            ax.scatter([x] * len(v), v, s=4, color=INK, lw=0, zorder=3)
    ax.set_xticks(range(len(CPUS)))
    ax.set_xticklabels([c[1].replace(", ", "\n") for c in CPUS], fontsize=5.8)
    ax.set_ylabel("regret (%)", fontsize=6.5)
    ax.set_ylim(0, 60)
    ax.set_yticks(range(0, 60, 10))
    clean(ax)
    ax.legend(loc="upper left", fontsize=6, frameon=False, ncol=3, handlelength=1.2, columnspacing=1.0,
              bbox_to_anchor=(0, 1.04))
    fig.tight_layout()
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
