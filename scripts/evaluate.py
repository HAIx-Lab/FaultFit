"""Step 3. Run test-time methods on the test users and write one accuracy per user, session and condition.

    python scripts/evaluate.py --dataset cho2017 --decoder eegnet --runs ea_online@faultfit sar@standard --folds 0 1

A run is <test-time method>@<training>. The seeds of a training form one ensemble.
"""
import argparse
import csv
from pathlib import Path

from _common import pick_device, run_dir

from faultfit.config import N_FOLDS, SEEDS
from faultfit.data import DATASETS
from faultfit.evaluate import CONDITIONS, evaluate
from faultfit.folds import load_fold
from faultfit.models import ARCHS
from faultfit.train import load_decoder

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--decoder", default="eegnet", choices=ARCHS)
    ap.add_argument("--runs", nargs="+", default=["ea_online@faultfit", "ea_online@standard", "sar@standard"])
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    ap.add_argument("--folds", type=int, nargs="+", help="default: all")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--data", default="work/data")
    ap.add_argument("--eegdenoisenet", default="work/eegdenoisenet")
    ap.add_argument("--work", default="work")
    ap.add_argument("--n-folds", type=int, help="as in train.py")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device, out = pick_device(a.device), Path(a.work) / "accuracy"
    out.mkdir(parents=True, exist_ok=True)
    for f in a.folds or range(a.n_folds or N_FOLDS[a.dataset]):
        fold, rows = load_fold(a.dataset, f, a.data, a.eegdenoisenet, a.n_folds), []
        for run in a.runs:
            method, training = run.split("@")
            models = [load_decoder(run_dir(a.work, a.dataset, a.decoder, training, method != "none", f, s), fold, device)
                      for s in a.seeds]
            for r in evaluate(models, fold, method, device, a.conditions):
                rows.append({"dataset": a.dataset, "decoder": a.decoder, "method": method, "training": training, **r})
            print(f"[evaluate] {a.dataset} {a.decoder} fold {f} {run} done", flush=True)
        path = out / f"{a.dataset}_{a.decoder}_fold{f}.csv"
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", path)
