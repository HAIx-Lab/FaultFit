"""Rebuild the paper's result tables from the published accuracies. No data, training or GPU needed.

    python scripts/reproduce_tables.py            # main comparisons, RoTTA, gain per method, fewer training users
"""
import csv
import json
from collections import defaultdict

from _common import ROOT

from faultfit.stats import compare, format_rows

DECODERS = ("eegnet", "shallow", "conformer")
CONDITIONS = ("clean", "simulated", "typical", "bad", "extreme", "held_out", "user_order", "real_artefacts")
METHODS = ("none", "ea_online", "ea_offline", "otta", "sar", "sotta", "ttime", "dualstage")


def load() -> dict:
    """{(experiment, decoder, method, training, percent, condition): {(dataset, user): accuracy}}"""
    out = defaultdict(dict)
    with open(ROOT / "results" / "per_user_accuracy.csv") as f:
        for r in csv.DictReader(f):
            out[r["experiment"], r["decoder"], r["method"], r["training"], int(r["percent_training_users"]),
                r["condition"]][r["dataset"], int(r["user"])] = float(r["accuracy"])
    return out


def gain(a: dict, b: dict):
    users = set(a) & set(b)
    return 100 * sum(a[u] - b[u] for u in users) / len(users) if users else None


def three_seeds(acc: dict):
    """accuracy(decoder, method, training, condition) with three seeds for every decoder (EEGNet's are in `main`)."""
    return lambda d, m, t, c: acc.get(("main" if d == "eegnet" else "three_seeds", d, m, t, 100, c), {})


def rotta_rows(acc: dict) -> tuple[list, list]:
    """FaultFit with online EA minus RoTTA on standard decoders; RoTTA minus online EA, both on FaultFit decoders."""
    fn = lambda d, m, t, c: acc.get(("rotta", d, m, t, 100, c), {})
    ea, std, ff = ("ea_online", "faultfit"), ("rotta", "standard"), ("rotta", "faultfit")
    return tuple(compare(fn, [{"decoder": d, "kind": "superiority", "a": a, "b": b, "condition": c} for d in DECODERS
                              for c in ("clean", "simulated", "user_order", "held_out", "real_artefacts")])
                 for a, b in ((ea, std), (ff, ea)))


if __name__ == "__main__":
    acc = load()
    main = lambda d, m, t, c: acc.get(("main", d, m, t, 100, c), {})
    print("Main comparisons, three-seed ensembles (Table III)\n")
    print(format_rows(compare(three_seeds(acc))))
    print("\n\nMain comparisons as frozen before the final run: ShallowConvNet and EEG Conformer with one seed "
          "(supplement; recomputed from the per-user accuracies)\n")
    print(format_rows(compare(main)))
    for title, rows in zip(("FaultFit with online EA minus RoTTA on standard decoders",
                            "RoTTA minus online EA, both on FaultFit decoders"), rotta_rows(acc)):
        print(f"\n\n{title} (supplement)\n")
        print(format_rows(rows))

    later = {r["condition"]: 100 * r["diff"]
             for r in json.loads((ROOT / "results" / "offline_ea_gain_later_run.json").read_text())}
    print("\n\nFaultFit's gain over standard training per method and condition (pp)\n")
    print(f"{'decoder':10s} {'method':11s}" + "".join(f"{c[:10]:>11s}" for c in CONDITIONS))
    for d in DECODERS:
        for m in METHODS:
            g = [gain(main(d, m, "faultfit", c), main(d, m, "standard", c)) for c in CONDITIONS]
            if (d, m) == ("eegnet", "ea_offline"):       # four cells come from a later run (summary only)
                g = [later.get(c, v) for c, v in zip(CONDITIONS, g)]
            if any(v is not None for v in g):
                print(f"{d:10s} {m:11s}" + "".join(f"{v:+11.2f}" if v is not None else f"{'-':>11s}" for v in g))

    print("\n\nFewer training users (EEGNet, one seed, online EA): accuracy (%), standard -> FaultFit\n")
    for c in ("clean", "simulated", "held_out", "user_order", "real_artefacts"):
        cells = []
        for pct in (25, 50, 100):
            s, f = (acc["fewer_users", "eegnet", "ea_online", t, pct, c] for t in ("standard", "faultfit"))
            cells.append(f"{pct:3d}%: {100 * sum(s.values()) / len(s):.1f} -> {100 * sum(f.values()) / len(f):.1f}")
        print(f"{c:15s} " + "   ".join(cells))
