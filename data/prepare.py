"""Download MedMNIST data and export the 224x224 JPEG files for the heavy workload (not timed).

    python data/prepare.py --dataset organamnist --subset 12800
    python data/prepare.py --dataset organamnist --subset 0 --splits train val   # full splits (E4)

Note: the 224x224 OrganAMNIST file is several GB; make sure there is enough disk space."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pcb.data import export_jpeg, load_arrays  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="organamnist", choices=["organamnist", "organsmnist", "synthetic"])
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--subset", type=int, default=12800, help="training subset size; 0 = full split")
    ap.add_argument("--splits", nargs="+", default=["train"])
    ap.add_argument("--quality", type=int, default=95)
    a = ap.parse_args()
    for split in a.splits:
        n_sub = a.subset if (split == "train" and a.subset) else None
        imgs, _ = load_arrays(a.dataset, split, 28, a.root, n_sub)
        print(f"{split} 28x28: {len(imgs)} images ready")
        out = export_jpeg(a.dataset, split, a.root, n_sub, a.quality)
        print(f"{split} 224x224 JPEG -> {out}")


if __name__ == "__main__":
    main()
