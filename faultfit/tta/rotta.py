"""RoTTA (Yuan, Xie, Li, "Robust Test-Time Adaptation in Dynamic Scenarios", CVPR 2023), port.

Source: github.com/BIT-DA/RoTTA, core/adapter/rotta.py, core/utils/memory.py (CSTU), core/utils/bn_layers.py
(RobustBN), core/utils/utils.py (timeliness reweighting); reimplemented from the paper and that code. MIT License,
Copyright (c) 2023 BITDA @ Beijing Institute of Technology (full text: THIRD_PARTY_LICENSES.md).

RoTTA is designed for temporally correlated, class-imbalanced test streams, the condition of user-driven trial order.
Kept from the official code:
  - robust batch normalisation (RBN): every BN layer normalises with global statistics, initialised from the source
    model and moved towards each update batch's statistics with momentum alpha = 0.05;
  - category-balanced sampling with timeliness and uncertainty (CSTU): the incoming trial enters the memory under the
    teacher's pseudo-label with its prediction entropy; a class below its share (capacity / classes) takes it while
    the memory has room, otherwise the majority classes give way; an item is replaced only if its heuristic score
    lambda_t / (1 + exp(-age / capacity)) + lambda_u * entropy / ln K is higher than the newcomer's; ages grow by one
    per trial;
  - teacher-student: the teacher (an EMA of the student, nu = 0.001) predicts every incoming trial; every update_every
    trials the student takes one Adam step (betas 0.9, 0.999, no weight decay) on the RBN affine parameters,
    minimising the timeliness-weighted (exp(-age/C) / (1 + exp(-age/C))) cross-entropy between the teacher's output on
    the memory batch and the student's output on its strongly augmented copy; both models run their RBN layers in
    train mode during the update, so both move their global statistics;
  - prediction before adaptation.
Deviations (and reasons):
  1. Front end: online EA, as for every method; the memory holds each trial as aligned on its arrival.
  2. Memory capacity and update interval are ROTTA["capacity"] and ROTTA["update_every"] (16) instead of 64: an EEG
     stream has 45-240 trials, so 64 would give at most three updates.
  3. Strong augmentation: the official image transforms are replaced by EEG ones (per-channel gain within +-10%,
     Gaussian noise at 10% of each channel's standard deviation, circular time shift of up to 8 samples).
  4. Train mode applies to the RBN layers only, so dropout stays off (as in the SoTTA port).
  5. The learning rate is chosen on clean validation streams from ROTTA["lr_grid"], like every baseline's settings.
  6. Augmentation draws from a seeded generator, so a stream's result does not depend on execution order.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from ..align import OnlineAligner
from ..config import ROTTA, SEED


class RobustBN(nn.Module):
    """A BN layer that normalises with global statistics updated by momentum alpha from each train-mode batch."""

    def __init__(self, bn: nn.modules.batchnorm._BatchNorm, alpha: float):
        super().__init__()
        if bn.running_mean is None or bn.running_var is None:
            raise ValueError("RobustBN needs the source model's running statistics")
        self.alpha, self.eps = float(alpha), float(bn.eps)
        self.weight = nn.Parameter(bn.weight.detach().clone()) if bn.weight is not None else None
        self.bias = nn.Parameter(bn.bias.detach().clone()) if bn.bias is not None else None
        self.register_buffer("mean", bn.running_mean.detach().clone())
        self.register_buffer("var", bn.running_var.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = [1, -1] + [1] * (x.dim() - 2)
        if self.training:
            b_var, b_mean = torch.var_mean(x, dim=[0] + list(range(2, x.dim())), unbiased=False)
            mean = (1 - self.alpha) * self.mean + self.alpha * b_mean
            var = (1 - self.alpha) * self.var + self.alpha * b_var
            self.mean.copy_(mean.detach())
            self.var.copy_(var.detach())
        else:
            mean, var = self.mean, self.var
        y = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + self.eps)
        if self.weight is not None:
            y = y * self.weight.view(shape)
        if self.bias is not None:
            y = y + self.bias.view(shape)
        return y


def to_robust(model: nn.Module, alpha: float) -> nn.Module:
    """Replace every BN layer of `model` (in place) by a RobustBN; returns the model."""
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.modules.batchnorm._BatchNorm):
                setattr(mod, name, RobustBN(child, alpha))
    return model


def rbn_layers(model) -> list:
    return [m for m in model.modules() if isinstance(m, RobustBN)]


def rbn_params(model) -> list:
    return [p for m in rbn_layers(model) for p in (m.weight, m.bias) if p is not None]


class CSTU:
    """Category-balanced memory with timeliness and uncertainty; items are [x, entropy, age]."""

    def __init__(self, capacity: int, n_classes: int, lambda_t: float, lambda_u: float):
        self.capacity, self.K = int(capacity), int(n_classes)
        self.per_class = self.capacity / self.K
        self.lambda_t, self.lambda_u = float(lambda_t), float(lambda_u)
        self.data = [[] for _ in range(self.K)]

    def occupancy(self) -> int:
        return sum(len(d) for d in self.data)

    def score(self, age: float, unc: float) -> float:
        return self.lambda_t / (1 + math.exp(-age / self.capacity)) + self.lambda_u * unc / math.log(self.K)

    def add(self, x, cls: int, unc: float) -> bool:
        cls = int(cls)
        ok = self._make_room(cls, self.score(0, unc))
        if ok:
            self.data[cls].append([x, float(unc), 0])
        for d in self.data:
            for it in d:
                it[2] += 1
        return ok

    def _make_room(self, cls: int, new: float) -> bool:
        if len(self.data[cls]) < self.per_class:
            if self.occupancy() < self.capacity:
                return True
            sizes = [len(d) for d in self.data]
            return self._remove_from([k for k, s in enumerate(sizes) if s == max(sizes)], new)
        return self._remove_from([cls], new)

    def _remove_from(self, classes, new: float) -> bool:
        best, where = None, None
        for k in classes:
            for i, (_, unc, age) in enumerate(self.data[k]):
                s = self.score(age, unc)
                if best is None or s > best:
                    best, where = s, (k, i)
        if where is not None and best > new:
            del self.data[where[0]][where[1]]
            return True
        return False

    def batch(self) -> tuple:
        items = [it for d in self.data for it in d]
        return [it[0] for it in items], [it[2] for it in items]


def timeliness(ages: torch.Tensor, capacity: int) -> torch.Tensor:
    e = torch.exp(-ages / float(capacity))
    return e / (1 + e)


def strong_aug(B: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """EEG stand-in for RoTTA's strong image augmentation: channel gain, Gaussian noise, circular time shift."""
    n, C, _ = B.shape
    gain = 1 + ROTTA["scale"] * (2 * torch.rand(n, C, 1, generator=g) - 1)
    std = B.std(dim=-1, keepdim=True)
    Y = B * gain.to(B) + ROTTA["noise"] * std * torch.randn(B.shape, generator=g).to(B)
    shifts = torch.randint(-ROTTA["shift"], ROTTA["shift"] + 1, (n,), generator=g)
    return torch.stack([torch.roll(y, int(s), dims=-1) for y, s in zip(Y, shifts)])


def _set_rbn_train(model, flag: bool) -> None:
    model.eval()
    for m in rbn_layers(model):
        m.train(flag)


def adapt(model, Xn: np.ndarray, device, hp: dict) -> np.ndarray:
    """One session [n, K]: the teacher predicts trial t, the trial enters the memory, and every update_every
    trials the student takes one step on the memory and the teacher follows by EMA. `model` is not modified."""
    student = to_robust(copy.deepcopy(model), ROTTA["alpha"]).to(device)
    teacher = copy.deepcopy(student)
    for p in student.parameters():
        p.requires_grad_(False)
    params = rbn_params(student)
    for p in params:
        p.requires_grad_(True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    lr = float(hp.get("lr", ROTTA["lr_grid"][-1]))
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0) if lr > 0 and params else None
    al = OnlineAligner()
    mem, probs, g = None, [], torch.Generator().manual_seed(SEED)
    cap, every = int(ROTTA["capacity"]), int(ROTTA["update_every"])
    for t, x in enumerate(Xn, start=1):
        xt = torch.from_numpy(np.ascontiguousarray(al.transform(np.asarray(x, np.float32)))).to(device)
        with torch.no_grad():
            _set_rbn_train(teacher, False)
            p = torch.softmax(teacher(xt[None]).float(), dim=-1)[0]
        probs.append(p.cpu().numpy())
        if mem is None:
            mem = CSTU(cap, len(p), ROTTA["lambda_t"], ROTTA["lambda_u"])
        unc = float(-(p * torch.log(p.clamp_min(1e-12))).sum())
        mem.add(xt, int(p.argmax()), unc)
        if opt is None or t % every:
            continue
        xs, ages = mem.batch()
        if not xs:
            continue
        B = torch.stack(xs)
        w = timeliness(torch.as_tensor(ages, dtype=torch.float32, device=device), cap)
        try:
            _set_rbn_train(teacher, True)
            _set_rbn_train(student, True)
            with torch.no_grad():
                target = torch.softmax(teacher(B).float(), dim=-1)
            with torch.enable_grad():
                out = student(strong_aug(B.cpu(), g).to(device)).float()
                loss = (-(target * torch.log_softmax(out, dim=-1)).sum(-1) * w).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), student.parameters()):
                    pt.mul_(1 - ROTTA["nu"]).add_(ps.detach(), alpha=ROTTA["nu"])
        finally:
            _set_rbn_train(teacher, False)
            _set_rbn_train(student, False)
    return np.stack(probs)


def run(models: list, X: torch.Tensor, hp: dict, device) -> np.ndarray:
    """[M, n, n_classes]: each decoder adapts on its own copy (hp: lr)."""
    Xn = X.detach().cpu().numpy().astype(np.float32)
    cuda = [device.index or 0] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(SEED)
        return np.stack([adapt(m, Xn, device, hp) for m in models])
