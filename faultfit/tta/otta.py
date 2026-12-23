"""OTTA (Wimpff et al. 2024): online alignment, batch-norm statistics of the last 8 trials, one entropy step."""
from __future__ import annotations

import copy

import numpy as np
import torch

from .stream import StreamFrontEnd, bn_affine_params, run_front_end


def entropy_update(lr: float):
    """OTTA update step: one Adam step on the BN affine parameters, minimising mean entropy over the buffer."""
    state = {}

    def update(fe: StreamFrontEnd) -> None:
        if lr <= 0:
            return
        if "opt" not in state:
            state["opt"] = torch.optim.Adam(bn_affine_params(fe.model), lr=lr)
        with torch.enable_grad():
            fe.model.eval()  # BN statistics were updated by the front end; this pass only moves the affine
            p = torch.softmax(fe.forward(torch.stack(list(fe.buf))).float(), dim=-1)
            loss = -(p * torch.log(p.clamp_min(1e-12))).sum(-1).mean()
            state["opt"].zero_grad(set_to_none=True)
            loss.backward()
            state["opt"].step()
    return update


def run(models: list, X: torch.Tensor, hp: dict, device) -> np.ndarray:
    """[M, n, n_classes]: each decoder adapts on its own copy (hp: lr_ent)."""
    Xn = X.detach().cpu().numpy().astype(np.float32)
    return np.stack([run_front_end(copy.deepcopy(m).to(device), Xn, device, entropy_update(float(hp["lr_ent"])))
                     for m in models])
