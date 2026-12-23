"""Step 2. Train decoders on the training users of one or more folds.

    python scripts/train.py --dataset cho2017 --decoder eegnet --training standard faultfit --folds 0 1 --seeds 1 2 3
"""
import argparse

import numpy as np

from _common import learning_rate, pick_device, run_dir

from faultfit.config import N_FOLDS, SEEDS
from faultfit.data import DATASETS
from faultfit.folds import FIT, load_fold
from faultfit.models import ARCHS
from faultfit.train import TRAININGS, make_config, train_decoder


def keep_users(fold, fraction: float, fold_id: int):
    """The "fewer training users" experiment: a fixed, nested subset of the fold's training users."""
    users = np.unique(fold.subject[fold.trials(FIT)])
    perm = np.random.default_rng(1000 + fold_id).permutation(users)
    kept = {int(u) for u in perm[:min(len(users), max(2, int(round(fraction * len(users)))))]}
    fit = fold.trials(FIT)
    return fit[np.isin(fold.subject[fit], sorted(kept))], [r for r in fold.fit_rows if int(r["subject"]) in kept]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--decoder", default="eegnet", choices=ARCHS)
    ap.add_argument("--training", nargs="+", default=["standard", "faultfit"], choices=TRAININGS, metavar="TRAINING",
                    help="one or more of: " + ", ".join(TRAININGS))
    ap.add_argument("--folds", type=int, nargs="+", help="default: all")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--data", default="work/data")
    ap.add_argument("--eegdenoisenet", default="work/eegdenoisenet")
    ap.add_argument("--work", default="work")
    ap.add_argument("--unaligned", action="store_true", help='train without alignment, for the "no adaptation" baseline')
    ap.add_argument("--user-fraction", type=float, default=1.0)
    ap.add_argument("--lr", type=float, help="default: the paper's value for this fold")
    ap.add_argument("--epochs", type=int, help="default: the paper's value; set 1-2 for a quick check")
    ap.add_argument("--n-folds", type=int, help="default: the paper's value (10; IV-2a: 9)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = pick_device(a.device)
    for f in a.folds or range(a.n_folds or N_FOLDS[a.dataset]):
        fold = load_fold(a.dataset, f, a.data, a.eegdenoisenet, a.n_folds)
        trials, rows = (None, None) if a.user_fraction >= 1 else keep_users(fold, a.user_fraction, f)
        for training in a.training:
            lr = a.lr if a.lr or training.startswith("published") else learning_rate(a.dataset, a.decoder, f, not a.unaligned)
            for seed in a.seeds:
                cfg = make_config(a.decoder, training, seed, lr, aligned=not a.unaligned, num_workers=a.workers,
                                  **({"max_epochs": a.epochs} if a.epochs else {}))
                name = training + ("" if a.user_fraction >= 1 else f"_users{int(100 * a.user_fraction)}")
                out = run_dir(a.work, a.dataset, a.decoder, name, not a.unaligned, f, seed)
                if (out / "config.json").exists():
                    print(f"[train] {out} exists; skipped")
                    continue
                r = train_decoder(cfg, fold, out, device, trials=trials, rows=rows)
                print(f"[train] {a.dataset} {a.decoder} {name} fold {f} seed {seed}: validation score "
                      f"{r['val_score']:.3f} (epoch {r['best_epoch']})", flush=True)
