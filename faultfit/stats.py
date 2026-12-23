"""Statistics of the main comparisons. The unit of analysis is the user."""
from __future__ import annotations

import numpy as np

NI_MARGIN = 0.010                 # non-inferiority margin (accuracy)
N_BOOT = 10_000
DECODERS = ("eegnet", "shallow", "conformer")


def main_comparisons(generic: str = "randcorr") -> list[dict]:
    """The 15 comparisons fixed before the final run; `a` is always online EA on the FaultFit decoder. `generic` is the
    generic augmentation that scored best on PhysioNet."""
    a, sar, gen = ("ea_online", "faultfit"), ("sar", "standard"), ("ea_online", generic)
    rows = []
    for d in DECODERS:
        rows += [{"decoder": d, "kind": kind, "a": a, "b": b, "condition": c} for kind, b, c in (
            ("noninferiority", sar, "simulated"), ("noninferiority", sar, "real_artefacts"),
            ("superiority", sar, "user_order"), ("superiority", gen, "held_out"), ("superiority", gen, "real_artefacts"))]
    return rows


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order, n, out, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (n - i) * p[j]))
        out[j] = run
    return out


def paired(a: dict, b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Accuracies of the users present in both runs; keys are (dataset, user). The order (user ids as text) fixes which
    users each seeded bootstrap draw picks, so the intervals match the paper's."""
    users = sorted(set(a) & set(b), key=lambda u: (u[0], str(u[1])))
    return np.array([a[u] for u in users], float), np.array([b[u] for u in users], float)


def _boot_differences(A, B, seed: int = 0) -> np.ndarray:
    rng, n, out = np.random.default_rng(seed), len(A), np.empty(N_BOOT)
    for i in range(N_BOOT):
        j = rng.integers(0, n, n)
        out[i] = A[j].mean() - B[j].mean()
    return out


def superiority(a: dict, b: dict) -> dict:
    """Mean difference, 95% percentile interval and two-sided bootstrap p (users resampled)."""
    A, B = paired(a, b)
    d = _boot_differences(A, B)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {"diff": float((A - B).mean()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p": float(max(p, 1.0 / (N_BOOT + 1))), "n": len(A)}


def noninferiority(a: dict, b: dict, margin: float = NI_MARGIN) -> dict:
    """lo: one-sided 97.5% lower bound of a - b; p tests a - b <= -margin (twice the one-sided p)."""
    A, B = paired(a, b)
    d = _boot_differences(A, B)
    p = min(1.0, 2 * ((d <= -margin).sum() + 1) / (N_BOOT + 1))
    return {"diff": float((A - B).mean()), "lo": float(np.percentile(d, 2.5)), "hi": None, "p": float(p), "n": len(A)}


def compare(accuracy, comparisons=None) -> list[dict]:
    """accuracy(decoder, method, training, condition) -> {(dataset, user): accuracy}. Holm over all rows with data."""
    rows = []
    for c in comparisons or main_comparisons():
        a = accuracy(c["decoder"], *c["a"], c["condition"])
        b = accuracy(c["decoder"], *c["b"], c["condition"])
        if set(a) & set(b):
            rows.append({**c, **(noninferiority if c["kind"] == "noninferiority" else superiority)(a, b)})
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["holm_p"] = float(p)
        r["supported"] = bool(p < 0.05 and (r["lo"] > -NI_MARGIN if r["kind"] == "noninferiority" else r["lo"] > 0))
    return rows


def format_rows(rows) -> str:
    out = [f"{'comparison':40s} {'decoder':10s} {'condition':15s} {'n':>4s} {'diff (pp)':>9s}  {'95% CI or bound':18s} "
           f"{'Holm p':>7s}  supported"]
    for r in rows:
        ci = f">= {100 * r['lo']:+.2f}" if r["hi"] is None else f"[{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}]"
        name = f"{r['a'][0]}@{r['a'][1]} vs {r['b'][0]}@{r['b'][1]}"
        out.append(f"{name:40s} {r['decoder']:10s} {r['condition']:15s} {r['n']:4d} {100 * r['diff']:+9.2f}  {ci:18s} "
                   f"{r['holm_p']:7.3f}  {'yes' if r['supported'] else 'no'}")
    return "\n".join(out)
