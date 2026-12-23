"""Test-time methods. run_method(name, models, X, hp, device) -> class probabilities [n, K], averaged over the models.

X [n, C, T] is one session: preprocessed, scaled, NOT aligned, in the order the trials arrive. Every method predicts a
trial before it adapts on it, and no method sees a label. The input models are never modified.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from ..align import OnlineAligner, inv_sqrt, reference
from ..config import DUALSTAGE, LR_ENT_GRID, ROTTA, SOTTA
from . import dualstage, otta, rotta, sar, sotta, ttime

ADAPTIVE = {"otta": otta, "sar": sar, "sotta": sotta, "ttime": ttime, "dualstage": dualstage, "rotta": rotta}
METHODS = ("none", "ea_online", "ea_offline", *ADAPTIVE)
# settings that the methods' papers leave open, chosen per fold on clean validation sessions
GRIDS = {"otta": [{"lr_ent": lr} for lr in LR_ENT_GRID],
         "sar": [{"lr_ent": lr} for lr in LR_ENT_GRID],
         "sotta": [{"lr_ent": lr, "conf": c} for lr in LR_ENT_GRID for c in SOTTA["conf_grid"]],
         "dualstage": [{"lr": lr, "lam": lam} for lr in DUALSTAGE["lr_grid"] for lam in DUALSTAGE["lam_grid"]],
         "rotta": [{"lr": lr} for lr in ROTTA["lr_grid"]]}


@torch.no_grad()
def _predict(model, X: np.ndarray, device, bs: int = 512) -> np.ndarray:
    model = copy.deepcopy(model).to(device).eval()
    X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    return torch.cat([torch.softmax(model(X[i:i + bs].to(device)).float(), dim=-1).cpu()
                      for i in range(0, len(X), bs)]).numpy()


def run_method(name: str, models: list, X: torch.Tensor, hp: dict | None = None,
               device=torch.device("cpu")) -> np.ndarray:
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; known: {METHODS}")
    if name in ADAPTIVE:
        return np.asarray(ADAPTIVE[name].run(models, X, dict(hp or {}), device), dtype=np.float64).mean(0)
    Xn = X.detach().cpu().numpy().astype(np.float32)
    if name == "ea_online":        # FaultFit's deployment: gradient-free, causal
        aligner = OnlineAligner()
        Xn = np.stack([aligner.transform(x) for x in Xn])
    elif name == "ea_offline":     # not causal: whitened by the whole session's reference
        Xn = inv_sqrt(reference(Xn)) @ Xn
    return np.stack([_predict(m, Xn, device) for m in models]).astype(np.float64).mean(0)
