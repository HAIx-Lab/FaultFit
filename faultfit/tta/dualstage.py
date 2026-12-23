"""Dual-stage alignment and self-supervision, reimplemented from the paper (no code was released): S.-B. Duan, J.-L. Hao, T.-Y. Xiang, X.-H. Zhou, M.-J. Gui, X.-L. Xie, S.-Q. Liu, Z.-G. Hou, "Online
Adaptation via Dual-Stage Alignment and Self-Supervision for Fast-Calibration Brain-Computer Interfaces", arXiv
2509.19403v1 (2025).

Per incoming trial x_i, one trial per update:
  Stage 1, data space (Eq. 8-9): R^0 = R_train (the mean covariance of the training trials), and
      R^i = (n_{i-1} R^{i-1} + w cov(x_i)) / (n_{i-1} + w),   x~_i = (R^i)^(-1/2) x_i,   w = 500,
      where n counts the training trials plus the test trials already processed (n_0 = n_train, n_i = n_{i-1} + 1).
  Stage 2, representation space (Eq. 10-11): at every BN layer, with e_i the trial's input to that layer,
      mu_i  = (1 - a) mu_{i-1} + a mu(e_i),
      s2_i  = (1 - a) s2_{i-1} + a s2(e_i) + a (1 - a) (mu(e_i) - mu_{i-1})^2,   a = 0.7,
      and the layer normalises e_i with (mu_i, s2_i).
  Self-supervision (Eq. 12, 15-18): y* = argmax_k q(k | x~_i); the soft pseudo-label puts A_val (the validation
      accuracy) on y* and (1 - A_val) / (K - 1) on each other class;
      L_Ent = -sum_k q log q,   L_CE = -sum_k p^(k) log q(k | x~_i),   L = L_Ent + lambda (L_CE - L_Ent);
      one gradient-descent step (Eq. 3) on the trial.
Choices the paper leaves open, and what we did:
  1. The trial is predicted after both alignment stages and before the gradient step (predict, then adapt, as every
     method here).
  2. The step is plain SGD (Eq. 3) on all decoder parameters ("the model parameters"); its lr (not given) and lambda
     are chosen on validation streams over DUALSTAGE["lr_grid"] x DUALSTAGE["lam_grid"] (the paper grid-searched lambda
     in [0.1, 1.9], best 1.1-1.4). The gradient pass runs in eval mode on the stage-2 statistics: a single trial has no
     batch statistics, and dropout stays off.
  3. A_val is the source model's mean user accuracy on the fold's clean validation streams under online EA (the paper:
     the last 20% of each training subject's trials).
  4. Shared conventions: the covariance is trial_cov (x x^T / T; the trials are band-passed, near zero mean) and the
     whitener inv_sqrt with the shared shrinkage (the paper reports none); every BN layer takes stage 2; the backbone
     keeps its own BN epsilon (the paper's 3e-5 is its own model's).
"""
from __future__ import annotations

import copy
from functools import partial

import numpy as np
import torch

from ..align import inv_sqrt, trial_cov
from ..config import DUALSTAGE, SEED
from .stream import bn_layers


class DualStageAligner:
    """Stage 1 (Eq. 8-9): the reference starts at the training reference and takes each test trial with weight w."""

    def __init__(self, R_train, n_train, omega: float = DUALSTAGE["omega"], eps=None):
        self.R = np.asarray(R_train, dtype=np.float64)
        self.n, self.omega, self.eps = float(n_train), float(omega), eps

    def transform(self, x) -> np.ndarray:
        x = np.asarray(x)
        self.R = (self.n * self.R + self.omega * trial_cov(x)) / (self.n + self.omega)
        self.n += 1.0
        return (inv_sqrt(self.R, self.eps) @ x).astype(x.dtype, copy=False)


@torch.no_grad()
def bn_trial_update(bn, e: torch.Tensor, alpha: float) -> None:
    """Stage 2 (Eq. 11) for one BN layer and one trial's input e [1, C, ...]."""
    dims = [d for d in range(e.dim()) if d != 1]
    mu, var = e.mean(dim=dims), e.var(dim=dims, unbiased=False)
    m0, v0 = bn.running_mean.clone(), bn.running_var.clone()
    bn.running_mean.copy_((1.0 - alpha) * m0 + alpha * mu)
    bn.running_var.copy_((1.0 - alpha) * v0 + alpha * var + alpha * (1.0 - alpha) * (mu - m0) ** 2)


def _pre_hook(alpha, module, inputs):
    bn_trial_update(module, inputs[0], alpha)


def dualstage_loss(logits: torch.Tensor, a_val: float, lam: float) -> torch.Tensor:
    """Eq. 18 on a batch of logits [B, K], with the accuracy-calibrated soft pseudo-label of Eq. 15-16."""
    logq = torch.log_softmax(logits.float(), dim=-1)
    q = logq.exp()
    K = q.shape[-1]
    p_hat = torch.full_like(q, (1.0 - a_val) / (K - 1))
    p_hat.scatter_(-1, q.argmax(-1, keepdim=True), a_val)
    ent = -(q * logq).sum(-1).mean()
    ce = -(p_hat * logq).sum(-1).mean()
    return ent + lam * (ce - ent)


def adapt(model, Xn: np.ndarray, device, hp: dict) -> np.ndarray:
    """One session [n, K]; adapts `model` in place."""
    al = DualStageAligner(hp["R_train"], hp["n_train"])
    lr, lam, a_val, alpha = float(hp["lr"]), float(hp["lam"]), float(hp["a_val"]), DUALSTAGE["alpha"]
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    model.eval()
    probs = []
    cuda = [device.index or 0] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(SEED)
        for x in Xn:
            xt = torch.from_numpy(np.ascontiguousarray(al.transform(np.asarray(x, np.float32)))).to(device)[None]
            hooks = [bn.register_forward_pre_hook(partial(_pre_hook, alpha)) for bn in bn_layers(model)]
            try:
                with torch.no_grad():
                    p = torch.softmax(model(xt).float(), dim=-1)[0].cpu()
            finally:
                for h in hooks:
                    h.remove()
            probs.append(p.numpy())
            with torch.enable_grad():
                loss = dualstage_loss(model(xt), a_val, lam)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
    return np.stack(probs)


def run(models: list, X: torch.Tensor, hp: dict, device) -> np.ndarray:
    """[M, n, n_classes]. hp: lr, lam, a_val (validation accuracy), R_train and n_train (training reference)."""
    Xn = X.detach().cpu().numpy().astype(np.float32)
    return np.stack([adapt(copy.deepcopy(m).to(device), Xn, device, hp) for m in models])
