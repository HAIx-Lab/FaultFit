"""T-TIME (Li et al., IEEE TBME 2024), port of the official online algorithm.

Source: github.com/sylyoung/DeepTransferEEG, tl/ttime.py, tl/ttime_ensemble.py and tl/utils/loss.py, commit
8b50aa1b7754757a9e138fb1f81658e77bf5db39, MIT License, Copyright (c) 2023 siyangli (full text: THIRD_PARTY_LICENSES.md).

Kept from the official code: predict trial i in eval mode before any update on it; once 8 trials are buffered, one Adam
step (lr 1e-3) on all parameters in train mode over the last 8 trials; loss = mean conditional entropy of
softmax(logits / 2) plus the balanced marginal term; each seed model adapts on its own, and SML_soft combines them (weights
from the principal eigenvector of the Gram matrix of the members' soft predictions so far).
Deviations: alignment is the shared online aligner (same shrinkage as every method), and buffered trials keep the
alignment of their arrival; the batch-norm running statistics are updated once per trial by the shared front end, so the
train-mode pass runs with momentum 0; the binary combination is clipped to [0, 1].
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from .stream import bn_layers, run_front_end

LR, TEMPERATURE, EPSILON = 1e-3, 2.0, 1e-5


def ttime_loss(logits: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logits.float() / TEMPERATURE, dim=-1)
    conditional_entropy = (-p * torch.log(p + EPSILON)).sum(-1).mean()
    m = p.mean(0)
    return conditional_entropy + (m * torch.log(m + EPSILON)).sum()


def ttime_update(lr: float):
    state = {}

    def update(fe) -> None:
        if len(fe.buf) < fe.buf.maxlen:
            return
        if "opt" not in state:
            state["opt"] = torch.optim.Adam(fe.model.parameters(), lr=lr)
        bns = bn_layers(fe.model)
        saved = [b.momentum for b in bns]
        for b in bns:
            b.momentum = 0.0
        try:
            with torch.enable_grad():
                fe.model.train()
                loss = ttime_loss(fe.forward(torch.stack(list(fe.buf))))
                state["opt"].zero_grad(set_to_none=True)
                loss.backward()
                state["opt"].step()
        finally:
            for b, mo in zip(bns, saved):
                b.momentum = mo
            fe.model.eval()
    return update


def _gram_weights(S: np.ndarray) -> np.ndarray:
    """Official SML_soft weights for soft predictions S [M, t]: principal eigenvector of S S^T over its sum."""
    v = np.linalg.eigh(S @ S.T)[1][:, -1]
    s = float(v.sum())
    return v / s if abs(s) > 1e-12 else np.full(len(v), 1.0 / len(v))


def sml_soft_combine(P: np.ndarray) -> np.ndarray:
    """Online SML_soft over member probabilities P [M, n, K] -> [n, K] (trial t uses trials 0..t);
    a plain average until more than M trials are available."""
    P = np.asarray(P, dtype=np.float64)
    M, n, K = P.shape
    out = np.empty((n, K))
    for t in range(n):
        if t + 1 <= M:
            out[t] = P[:, t].mean(0)
        elif K == 2:
            p1 = float(np.clip(_gram_weights(P[:, :t + 1, 1]) @ P[:, t, 1], 0.0, 1.0))
            out[t] = (1.0 - p1, p1)
        else:
            v = np.clip([_gram_weights(P[:, :t + 1, k]) @ P[:, t, k] for k in range(K)], 0.0, None)
            out[t] = v / v.sum() if v.sum() > 0 else P[:, t].mean(0)
    return out


def run(models: list, X: torch.Tensor, hp: dict, device) -> np.ndarray:
    """[1, n, n_classes]: each decoder adapts on its own copy; SML_soft combines them online (hp: optional lr)."""
    Xn = X.detach().cpu().numpy().astype(np.float32)
    P = [run_front_end(copy.deepcopy(m).to(device), Xn, device, ttime_update(float(hp.get("lr", LR)))) for m in models]
    return sml_soft_combine(np.stack(P))[None]
