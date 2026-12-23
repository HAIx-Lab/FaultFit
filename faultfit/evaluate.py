"""Evaluation: every test session in every condition, trial by trial, through every test-time method."""
from __future__ import annotations

import numpy as np
import torch

from .fault_model import ALL_COMPONENTS, HELD_OUT, apply_session, profile_seed, sample_profile
from .folds import FIT, TEST, VAL, Fold
from .orders import order_stream
from .tta import GRIDS, run_method

# condition -> noise seeds averaged per user
CONDITIONS = {"clean": (0,), "simulated": (0, 1, 2), "typical": (0,), "bad": (0,), "extreme": (0,), "held_out": (0,),
              "user_order": (0, 1, 2), "real_artefacts": (0,)}
REPEAT = 0.9                       # user-driven order: probability of repeating the previous class
_TAG = {"simulated": "population", "user_order": "population", "real_artefacts": "population", "held_out": "heldout"}


def session_profile(fold: Fold, k: int, condition: str, seed: int):
    """The fault profile of test session k (None: clean). Simulated, user-driven-order and real-artefact sessions share
    one profile per seed; the last takes its events from the user's own recordings."""
    if condition == "clean":
        return None
    s, se = (int(v) for v in fold.keys[k])
    rng = np.random.default_rng(profile_seed(s, se, _TAG.get(condition, condition), seed))
    kw = {"level": condition} if condition in ("typical", "bad", "extreme") else {}
    return sample_profile(fold.all_rows, rng, fold.eval_ctx.pos, components=ALL_COMPONENTS,
                          real=condition == "real_artefacts", force=HELD_OUT if condition == "held_out" else frozenset(),
                          **kw)


def session_input(fold: Fold, k: int, trials, condition: str, seed: int) -> tuple[torch.Tensor, np.ndarray]:
    """(X [n, C, T] as the decoder sees it before alignment, trial ids in the order they arrive)."""
    idx = order_stream(trials, fold.y[trials], REPEAT if condition == "user_order" else None, seed)
    profile = session_profile(fold, k, condition, seed)
    raw = fold.X[idx]
    if profile is not None:
        s, se = (int(v) for v in fold.keys[k])
        tag = {"simulated": "population", "user_order": "population", "real_artefacts": "real",
               "held_out": "heldout"}.get(condition, condition)
        raw = apply_session(fold, idx, profile, seed=profile_seed(s, se, f"{tag}-x", seed))
    return torch.from_numpy(np.stack([fold.prep(x) for x in raw])), idx


def training_reference(fold: Fold) -> tuple[np.ndarray, int]:
    """(mean covariance of the training trials, their number): dual-stage alignment starts from it."""
    fit = np.flatnonzero(fold.role == FIT)
    n = np.array([(fold.stream == k).sum() for k in fit], dtype=np.float64)
    return np.einsum("k,kij->ij", n / n.sum(), fold.R[fit]), int(n.sum())


def choose_settings(method: str, models: list, fold: Fold, device) -> dict:
    """The candidate of GRIDS[method] with the best mean user accuracy on the clean validation sessions."""
    if method not in GRIDS:
        return {}
    sessions = {k: session_input(fold, k, tr, "clean", 0) for k, tr in fold.streams(VAL).items()}

    def score(name, hp) -> float:
        acc = {}
        for k, (X, idx) in sessions.items():
            p = run_method(name, models[:1] if name == "rotta" else models, X, hp, device)
            acc.setdefault(int(fold.keys[k, 0]), []).append(float((p.argmax(-1) == fold.y[idx]).mean()))
        return float(np.mean([np.mean(v) for v in acc.values()]))

    extra = {}
    if method == "dualstage":
        R, n = training_reference(fold)
        extra = {"R_train": R, "n_train": n, "a_val": score("ea_online", {})}
    grid = [{**hp, **extra} for hp in GRIDS[method]]
    return max(grid, key=lambda hp: score(method, hp))      # ties: the first candidate


def evaluate(models: list, fold: Fold, method: str, device, conditions=None, hp: dict | None = None) -> list[dict]:
    """[{condition, seed, user, session, accuracy, n_trials}] on the fold's test users."""
    hp = choose_settings(method, models, fold, device) if hp is None else hp
    rows = []
    for condition in conditions or CONDITIONS:
        if condition == "real_artefacts" and fold.eval_ctx.real_pools is None:
            continue
        for seed in CONDITIONS[condition]:
            for k, trials in fold.streams(TEST).items():
                X, idx = session_input(fold, k, trials, condition, seed)
                p = run_method(method, models, X, hp, device)
                ok = np.isfinite(p).all()        # a diverged adaptation: NaN, and the user is left out of that run
                rows.append({"condition": condition, "seed": seed, "user": int(fold.keys[k, 0]),
                             "session": int(fold.keys[k, 1]), "n_trials": len(idx),
                             "accuracy": float((p.argmax(-1) == fold.y[idx]).mean()) if ok else float("nan")})
    return rows
