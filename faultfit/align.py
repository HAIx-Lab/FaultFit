"""Euclidean alignment (He & Wu 2020), offline per session or online per trial, with a shrunk reference.

Inputs are preprocessed, scaled trials [C, T]. The shrinkage keeps the whitener stable when channels are dead or bridged.
"""
from __future__ import annotations

import numpy as np

from .config import EPS_SHRINK


def trial_cov(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x @ np.swapaxes(x, -1, -2) / x.shape[-1]


def shrink(R, eps: float = EPS_SHRINK) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    C = R.shape[-1]
    return (1.0 - eps) * R + eps * np.trace(R) / C * np.eye(C)


def inv_sqrt(R, eps: float | None = None) -> np.ndarray:
    """R^(-1/2) after shrinkage; eps=None is EPS_SHRINK."""
    R = shrink(R) if eps is None else shrink(R, eps)
    w, V = np.linalg.eigh(0.5 * (R + R.T))
    w = np.maximum(w, max(float(w.max()) * 1e-10, 1e-12))  # all-zero input stays finite
    return (V / np.sqrt(w)) @ V.T


def reference(X) -> np.ndarray:
    return trial_cov(X).mean(axis=0)


class OnlineAligner:
    """Gradient-free deployment: trial t is whitened by the shrunk mean covariance of trials 1..t of the session."""

    def __init__(self, eps: float | None = None):
        self.eps, self.sum, self.t = eps, None, 0

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        c = trial_cov(x)
        self.sum = c if self.sum is None else self.sum + c
        self.t += 1
        return (inv_sqrt(self.sum / self.t, self.eps) @ x).astype(x.dtype, copy=False)
