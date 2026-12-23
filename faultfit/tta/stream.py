"""The causal front end of the adaptive methods: predict trial t from trials < t plus its own unlabelled covariance."""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

from ..align import OnlineAligner
from ..config import BN_MOMENTUM, BUFFER, SEED


def bn_layers(model) -> list:
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def bn_affine_params(model) -> list:
    return [p for m in bn_layers(model) for p in (m.weight, m.bias) if p is not None]


class StreamFrontEnd:
    """Shared by OTTA, SAR and T-TIME: align trial t online, predict it, then update the batch-norm statistics over the
    last BUFFER aligned trials."""

    def __init__(self, model, device=torch.device("cpu"), eps: float | None = None):
        self.model, self.device = model, device
        self.aligner = OnlineAligner(eps)
        self.buf = deque(maxlen=BUFFER)
        for bn in bn_layers(model):
            bn.momentum = BN_MOMENTUM

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @torch.no_grad()
    def step(self, x) -> torch.Tensor:
        xt = torch.from_numpy(np.ascontiguousarray(self.aligner.transform(np.asarray(x, np.float32)))).to(self.device)
        self.model.eval()
        p = torch.softmax(self.forward(xt[None]).float(), dim=-1)[0].cpu()
        self.buf.append(xt)
        for bn in bn_layers(self.model):  # only the normalisation layers; dropout stays off
            bn.train()
        self.forward(torch.stack(list(self.buf)))
        self.model.eval()
        return p


def run_front_end(model, Xn: np.ndarray, device, update, eps: float | None = None) -> np.ndarray:
    """One decoder on one session: predict trial t, then update on it. The RNG is fixed per session."""
    fe = StreamFrontEnd(model, device, eps)
    probs = []
    cuda = [device.index or 0] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(SEED)
        for x in Xn:
            probs.append(fe.step(x).numpy())
            update(fe)
    return np.stack(probs)
