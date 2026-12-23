"""SoTTA (Gong, Kim, Lee et al., "SoTTA: Robust Test-Time Adaptation on Noisy Data Streams", NeurIPS 2023), port.

Source: github.com/taeckyung/SoTTA, learner/sotta.py, utils/memory.py (HUS), utils/sam_optimizer.py, utils/loss_functions.py
(HLoss), learner/dnn.py (the optimizer) and tta.sh (the settings); main at bb5daf17046e69edbb5983ce70102af76540f28e
MIT License, Copyright (c) 2023 Taeckyung Lee (full text: THIRD_PARTY_LICENSES.md).

Kept from the official code:
  - only the normalisation layers' affine parameters adapt; every other weight is frozen;
  - high-confidence uniform-class sampling (HUS): the incoming trial's eval-mode softmax (no temperature) gives its
    pseudo-label and confidence; it is rejected when conf < threshold; a full memory evicts a random item of the largest
    class (the newcomer's own class when it is among the largest; other ties at random);
  - BN statistics are learned from the memory batch: the adaptation forwards run BN in train mode with momentum 0.2
    (use_learned_stats, bn_momentum 0.2); a one-item memory runs in eval mode, as the official code does;
  - loss: HLoss, the batch mean of -sum p log(p + 1e-6), p = softmax(logits / 1);
  - entropy-sharpness minimisation: SAM (rho 0.05, non-adaptive) around Adam (default betas, weight decay 0): step to
    w + rho g / ||g||, forward and backward there, return to w, then the Adam step with that gradient;
  - the incoming trial is predicted before the adaptation step.
Deviations (and reasons):
  1. Front end: online EA, as for every method; the memory holds each trial as aligned on its arrival.
  2. The memory holds per_class x classes trials (4 per class) and one adaptation step follows every trial, instead of 64
     images and a step every 64 samples: an EEG stream has 45-200 trials.
  3. Train mode applies to the BN layers only, so EEGNet's dropout stays off (the official ResNets have no dropout).
  4. The threshold and the learning rate are chosen on validation streams (conf in SOTTA["conf_grid"], lr_ent in
     LR_ENT_GRID) like every method's test-time settings; the official thresholds (0.99, 0.66, 0.33) were set
     per dataset too.
  5. Eviction draws from a seeded generator, so a stream's result does not depend on execution order.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from ..align import OnlineAligner
from ..config import SEED, SOTTA
from .stream import bn_affine_params, bn_layers


class HUSMemory:
    """High-confidence uniform-class memory: one list per pseudo-class, `capacity` items in all."""

    def __init__(self, capacity: int, threshold: float, n_classes: int, rng):
        self.capacity, self.threshold, self.rng = int(capacity), float(threshold), rng
        self.data = [[] for _ in range(int(n_classes))]

    def occupancy(self) -> int:
        return sum(len(d) for d in self.data)

    def add(self, x, cls: int, conf: float) -> bool:
        if conf < self.threshold:
            return False
        cls = int(cls)
        if self.occupancy() >= self.capacity:
            sizes = [len(d) for d in self.data]
            largest = [k for k, s in enumerate(sizes) if s == max(sizes)]
            victim = cls if cls in largest else largest[int(self.rng.integers(len(largest)))]
            del self.data[victim][int(self.rng.integers(len(self.data[victim])))]
        self.data[cls].append(x)
        return True

    def batch(self) -> list:
        return [x for d in self.data for x in d]


def hloss(logits: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logits.float() / SOTTA["temperature"], dim=-1)
    return (-(p * torch.log(p + 1e-6)).sum(-1)).mean()


class SottaUpdate:
    """One SAM-around-Adam step on the memory batch's mean entropy, BN affine parameters only."""

    def __init__(self, model, lr: float, rho: float = SOTTA["rho"]):
        self.model, self.lr, self.rho = model, float(lr), float(rho)
        self.params = bn_affine_params(model)
        keep = {id(p) for p in self.params}
        for p in model.parameters():
            p.requires_grad_(id(p) in keep)
        self.opt = torch.optim.Adam(self.params, lr=self.lr, weight_decay=0.0) if self.lr > 0 else None

    def __call__(self, forward, B: torch.Tensor) -> None:
        if self.opt is None or len(B) == 0:
            return
        for bn in bn_layers(self.model):  # BN statistics from the memory batch; one item: eval mode (official)
            bn.train(len(B) > 1)
        try:
            with torch.enable_grad():
                self.opt.zero_grad(set_to_none=True)
                hloss(forward(B)).backward()
                old = self._ascend()                     # SAM first step: w + e(w)
                self.opt.zero_grad(set_to_none=True)
                hloss(forward(B)).backward()
                self._restore(old)                       # second step: back to w, Adam with the perturbed gradient
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
        finally:
            self.model.eval()

    @torch.no_grad()
    def _ascend(self) -> list:
        grads = [p.grad for p in self.params if p.grad is not None]
        norm = torch.norm(torch.stack([g.norm(p=2) for g in grads]), p=2) if grads else torch.tensor(0.0)
        scale = self.rho / (norm + 1e-12)
        old = [p.detach().clone() for p in self.params]
        for p in self.params:
            if p.grad is not None:
                p.add_(p.grad * scale.to(p))
        return old

    @torch.no_grad()
    def _restore(self, old) -> None:
        for p, o in zip(self.params, old):
            p.copy_(o)


def adapt(model, Xn: np.ndarray, device, hp: dict) -> np.ndarray:
    """One session [n, K]: predict trial t, offer it to the memory, then one step on the memory (in place)."""
    aligner = OnlineAligner()
    for bn in bn_layers(model):
        bn.momentum = SOTTA["bn_momentum"]
    model.eval()
    upd = SottaUpdate(model, float(hp["lr_ent"]))
    conf, mem, probs = float(hp["conf"]), None, []
    cuda = [device.index or 0] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        for x in Xn:
            xt = torch.from_numpy(np.ascontiguousarray(aligner.transform(np.asarray(x, np.float32)))).to(device)
            with torch.no_grad():
                model.eval()
                p = torch.softmax(model(xt[None]).float(), dim=-1)[0].cpu()
            probs.append(p.numpy())
            if mem is None:
                mem = HUSMemory(SOTTA["per_class"] * len(p), conf, len(p), rng)
            mem.add(xt, int(p.argmax()), float(p.max()))
            B = mem.batch()
            if B:
                upd(model, torch.stack(B))
    return np.stack(probs)


def run(models: list, X: torch.Tensor, hp: dict, device) -> np.ndarray:
    """[M, n, n_classes]: each decoder adapts on its own copy (hp: lr_ent, conf)."""
    Xn = X.detach().cpu().numpy().astype(np.float32)
    return np.stack([adapt(copy.deepcopy(m).to(device), Xn, device, hp) for m in models])
