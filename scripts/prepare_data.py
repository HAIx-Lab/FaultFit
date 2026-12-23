"""Step 1. Read a dataset's original files once and measure how faulty its sessions are (no labels used).

    python scripts/prepare_data.py --dataset cho2017 --root /data/cho2017 --out work/data
"""
import argparse

import _common  # noqa: F401

from faultfit.data import DATASETS
from faultfit.folds import prepare_dataset

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--root", required=True, help="folder with the dataset's original files (see README)")
    ap.add_argument("--out", default="work/data")
    ap.add_argument("--subjects", type=int, nargs="+", help="a subset of users, for a quick check only")
    a = ap.parse_args()
    print("wrote", prepare_dataset(a.dataset, a.root, a.out, a.subjects))
