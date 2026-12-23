"""Step 4. The paper's main comparisons on your own accuracies (work/accuracy/*.csv)."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import _common  # noqa: F401

from faultfit.stats import compare, format_rows


def load(folder) -> dict:
    """{(decoder, method, training, condition): {(dataset, user): accuracy}}: sessions, then noise seeds averaged."""
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in sorted(Path(folder).glob("*.csv")):
        for r in csv.DictReader(open(path)):
            key = (r["decoder"], r["method"], r["training"], r["condition"])
            cells[key][r["dataset"], int(r["user"])][r["seed"]].append(float(r["accuracy"]))
    out = {}
    for key, users in cells.items():
        acc = {u: sum(sum(v) / len(v) for v in seeds.values()) / len(seeds) for u, seeds in users.items()}
        out[key] = {u: v for u, v in acc.items() if not math.isnan(v)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--accuracy", default="work/accuracy")
    acc = load(ap.parse_args().accuracy)
    rows = compare(lambda d, m, t, c: acc.get((d, m, t, c), {}))
    print(format_rows(rows) if rows else "no comparison has both of its runs yet")
