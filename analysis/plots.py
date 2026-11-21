"""Fig. 1: end-to-end throughput vs n_p for the light and heavy workloads (from P0 or E1).

    python analysis/plots.py --csv results/processed/e1_splits.csv --machine laptop-nandana --model resnet18
"""
import argparse
import csv
import os


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/processed/e1_splits.csv")
    ap.add_argument("--rq1", default="results/processed/rq1_summary.csv")
    ap.add_argument("--machine", required=True)
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--dataset", default="organamnist")
    ap.add_argument("--out", default="results/figures/fig1_throughput_vs_split.pdf")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv, encoding="utf-8"))
            if r["machine"] == a.machine and r["model"] == a.model and r["dataset"] == a.dataset]
    defaults = {r["workload"]: float(r["X_default"]) for r in csv.DictReader(open(a.rq1, encoding="utf-8"))
                if r["machine"] == a.machine and r["model"] == a.model and r["dataset"] == a.dataset and r["X_default"]}
    workloads = sorted({r["workload"] for r in rows}, key=lambda w: {"L": 0, "H": 1}.get(w, 2))
    fig, axes = plt.subplots(1, len(workloads), figsize=(3.5 * len(workloads), 2.6), squeeze=False)
    for ax, w in zip(axes[0], workloads):
        rs = sorted((r for r in rows if r["workload"] == w), key=lambda r: int(r["n_p"]))
        n = [int(r["n_p"]) for r in rs]
        x = [float(r["X_mean"]) for r in rs]
        sd = [float(r["X_sd"]) for r in rs]
        ax.errorbar(n, x, yerr=sd, marker="o", ms=3, capsize=2, color="#1f4e79", label="split (count-only)")
        if w in defaults:
            ax.axhline(defaults[w], ls="--", color="#c0504d", lw=1, label="PyTorch default")
        ax.set_title({"L": "Light (28×28)", "H": "Heavy (JPEG, crop 112×112)"}.get(w, w), fontsize=9)
        ax.set_xlabel("data workers $n_p$ ($n_t = N - n_p$)", fontsize=8)
        ax.set_ylabel("throughput (samples/s)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out)
    fig.savefig(a.out.rsplit(".", 1)[0] + ".png", dpi=200)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
