"""Paper Fig. 1: E1 throughput of every split, light and heavy workloads, both models.

    python analysis/fig_e1.py --machine laptop-nandana

Reads results/processed/e1_splits.csv and rq1_summary.csv (written by analysis/stats.py).
Mean +- SD over repetitions; dashed lines are the PyTorch default of the same model.
"""
import argparse
import csv
import os

MODELS = [("resnet18", "ResNet-18", "#2a78d6", "o", "-"), ("mobilenet_v2", "MobileNetV2", "#eb6834", "s", "-")]
TITLES = {"L": "Light (28 × 28, in memory)", "H": "Heavy (JPEG, crop 112 × 112)"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/processed/e1_splits.csv")
    ap.add_argument("--rq1", default="results/processed/rq1_summary.csv")
    ap.add_argument("--machine", required=True)
    ap.add_argument("--out", default="results/figures/fig_e1_splits.png")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv, encoding="utf-8")) if r["machine"] == a.machine]
    defaults = {(r["workload"], r["model"]): float(r["X_default"])
                for r in csv.DictReader(open(a.rq1, encoding="utf-8")) if r["machine"] == a.machine}

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 7, "mathtext.fontset": "stix", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(3.25, 1.75))
    for ax, w in zip(axes, ("L", "H")):
        for key, name, color, marker, ls in MODELS:
            rs = sorted((r for r in rows if r["workload"] == w and r["model"] == key), key=lambda r: int(r["n_p"]))
            n = [int(r["n_p"]) for r in rs]
            x = [float(r["X_mean"]) for r in rs]
            sd = [float(r["X_sd"]) for r in rs]
            ax.errorbar(n, x, yerr=sd, color=color, marker=marker, ms=2.6, lw=1.0, ls=ls, elinewidth=0.6,
                        capsize=1.2, label=name, zorder=3)
            if (w, key) in defaults:
                ax.axhline(defaults[(w, key)], color=color, lw=0.8, ls=(0, (3, 2)), zorder=2)
        ax.set_title(TITLES[w], fontsize=7, color=INK, pad=3)
        ax.set_xlabel("data workers $n_p$  ($n_t = 12 - n_p$)", fontsize=6.5)
        ax.set_xticks(range(0, 12, 2))
        ax.set_xlim(-0.5, 11.5)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.tick_params(labelsize=6, length=2, width=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("throughput (samples/s)", fontsize=6.5)
    h, l = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D

    h.append(Line2D([0], [0], color=MUTED, lw=0.8, ls=(0, (3, 2))))
    l.append("PyTorch default")
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.8)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=600)
    fig.savefig(a.out.rsplit(".", 1)[0] + ".pdf")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
