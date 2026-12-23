"""SAR (Niu et al., "Towards Stable Test-Time Adaptation in Dynamic Wild World", ICLR 2023), port.

Source: github.com/mr-eggplant/SAR, sar.py + sam.py + main.py, commit 20f6e24b17525f34503510afccedc0629b67b7c4,
BSD 3-Clause License, Copyright (c) niushuaicheng 2023 (full text: THIRD_PARTY_LICENSES.md).

Kept from the official code: reliable-entropy filter (entropy < 0.4 ln C), SAM (rho 0.05, non-adaptive) around an SGD
step (momentum 0.9) on the norm-layer affine parameters, the second forward re-filtered with the same margin among the
first-pass survivors, loss EMA 0.9/0.1, reset to the initial model and optimizer when the EMA < 0.2; prediction comes
before adaptation.
Deviations, with reasons:
  1. Front end: the shared StreamFrontEnd (online EA, BN running statistics over the last 8 trials, predict-then-adapt),
     identical to OTTA; the official model normalises each batch with its own statistics. Both forwards of the SAR step
     run in eval mode on that front end's statistics, as OTTA's entropy step does. The batch is the 8-trial buffer.
  2. A reset restores the member's initial BN affine parameters and optimizer state only; the BN running statistics
     belong to the shared front end and are kept (the official model has no running statistics to reset). A reset
     also clears the EMA (the paper's intent; the official forward() re-assigns the old EMA after reset).
  5. The reset threshold scales with the class count, 0.2 * ln C / ln 1000 (about 0.02 for C = 2): the official 0.2
     was set for ImageNet's 1000 classes, and with 2 classes every reliable-entropy loss lies below 0.4 ln 2 = 0.28,
     so 0.2 would reset almost every step.
  3. If no first-pass survivor passes the second filter, the SAM perturbation is undone and no step is taken (the
     official code back-propagates a NaN mean in that case).
  4. lr = hp["lr_ent"], chosen on validation streams like every method's test-time hyperparameters.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

from ..config import SAR
from .stream import bn_affine_params, run_front_end

SGD_MOMENTUM = 0.9


def _entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * torch.log(p.clamp_min(1e-12))).sum(-1)


class SarUpdate:
    """The SAR update step for one member's stream (state: SGD momentum, loss EMA, initial snapshot)."""

    def __init__(self, model, lr: float, n_classes: int, e0_frac: float | None = None, reset_ema: float | None = None):
        """Snapshot the member before any adaptation: a reset restores exactly this state. e0_frac and reset_ema
        default to the official values (config.SAR)."""
        e0 = SAR["e0_frac"] if e0_frac is None else float(e0_frac)
        r = SAR["reset_ema"] if reset_ema is None else float(reset_ema)
        self.lr, self.margin = float(lr), e0 * math.log(n_classes)
        self.reset = r * math.log(n_classes) / math.log(1000)
        self.ema, self.steps, self.resets = None, 0, 0
        self.model = model
        self.opt = torch.optim.SGD(bn_affine_params(model), lr=self.lr, momentum=SGD_MOMENTUM)
        self.init_affine = [p.detach().clone() for p in bn_affine_params(model)]
        self.init_opt = copy.deepcopy(self.opt.state_dict())

    def __call__(self, fe) -> None:
        if self.lr <= 0:
            return
        assert fe.model is self.model, "a SarUpdate serves the one member it was built for"
        params = bn_affine_params(fe.model)
        B = torch.stack(list(fe.buf))
        with torch.enable_grad():
            fe.model.eval()
            ent = _entropy(torch.softmax(fe.forward(B).float(), dim=-1))
            ids1 = torch.where(ent < self.margin)[0]
            if len(ids1) == 0:
                return
            self.opt.zero_grad(set_to_none=True)
            ent[ids1].mean().backward()
            old = self._ascend(params)                      # SAM first step: w + e(w)
            ent2 = _entropy(torch.softmax(fe.forward(B).float(), dim=-1))[ids1]
            ids2 = torch.where(ent2 < self.margin)[0]
            self.opt.zero_grad(set_to_none=True)
            if len(ids2) == 0:
                self._restore(params, old)
                return
            loss2 = ent2[ids2].mean()
            loss2.backward()
            self._restore(params, old)                      # SAM second step: back to w, then the SGD step
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
        self.steps += 1
        v = float(loss2.detach())
        self.ema = v if self.ema is None else 0.9 * self.ema + 0.1 * v
        if self.ema < self.reset:
            self._restore(params, self.init_affine)
            self.opt.load_state_dict(self.init_opt)
            self.ema = None
            self.resets += 1

    @torch.no_grad()
    def _ascend(self, params) -> list:
        grads = [p.grad for p in params if p.grad is not None]
        norm = torch.norm(torch.stack([g.norm(p=2) for g in grads]), p=2) if grads else torch.tensor(0.0)
        scale = SAR["sam_rho"] / (norm + 1e-12)
        old = [p.detach().clone() for p in params]
        for p in params:
            if p.grad is not None:
                p.add_(p.grad * scale.to(p))
        return old

    @torch.no_grad()
    def _restore(self, params, old) -> None:
        for p, o in zip(params, old):
            p.copy_(o)


def run(models: list, X: torch.Tensor, hp: dict, device) -> np.ndarray:
    """[M, n, n_classes]: each decoder adapts on its own copy (hp: lr_ent; optional e0_frac, reset_ema)."""
    Xn = X.detach().cpu().numpy().astype(np.float32)
    out = []
    for m in models:
        m = copy.deepcopy(m).to(device).eval()
        with torch.no_grad():  # the class count, from an eval-mode forward (changes no state)
            n_classes = m(torch.as_tensor(Xn[:1], device=device)).shape[-1]
        upd = SarUpdate(m, float(hp["lr_ent"]), n_classes, hp.get("e0_frac"), hp.get("reset_ema"))
        out.append(run_front_end(m, Xn, device, upd))
    return np.stack(out)
