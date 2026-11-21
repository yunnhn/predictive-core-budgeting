"""Write the environment record (paper Table II) to results/raw/env_<machine>_<time>.json.

    python scripts/env_record.py --machine laptop-nandana
Run this at the start of every session (laptops: once per day; Kaggle/Colab: every session)."""
import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pcb.envinfo import record  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default=platform.node())
    ap.add_argument("--cpus", default="auto", help="comma-separated logical CPU ids to override the budget")
    ap.add_argument("--out", default="results/raw")
    a = ap.parse_args()
    override = [int(c) for c in a.cpus.split(",")] if a.cpus != "auto" else "auto"
    rec = record(override, a.machine)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"env_{a.machine}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=str)
    print(f"CPU: {rec['cpu_model']}")
    print(f"physical={rec['topology']['physical_cores']} logical={rec['topology']['logical_cpus']}")
    print(f"budget B={rec['budget']} (N={rec['N']}, {rec['budget_source']})")
    print(f"torch default threads={rec['torch_default_threads']}  memory={rec['memory_total_gb']} GB")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
