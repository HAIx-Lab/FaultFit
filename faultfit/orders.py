"""User-driven trial order: each trial repeats the previous class with probability pi.

Labels decide only the order in which a session's trials arrive; no method ever receives them. No trial is dropped, and
each class keeps its recorded order; once a class is exhausted, the rest belong to the other.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .corruptions import condition_seed


def _markov(trials: np.ndarray, y: np.ndarray, pi: float, rng) -> np.ndarray:
    queues = {int(c): deque(int(t) for t, l in zip(trials, y) if l == c) for c in np.unique(y)}
    c = int(rng.choice([k for k in queues if queues[k]]))
    out = []
    while any(queues.values()):
        if not queues[c]:
            c = int(rng.choice([k for k in queues if queues[k]]))
        out.append(queues[c].popleft())
        if rng.random() >= pi:  # leave the class with probability 1 - pi
            others = [k for k in queues if k != c and queues[k]]
            if others:
                c = int(rng.choice(others))
    return np.asarray(out, dtype=np.int64)


def order_stream(trials: np.ndarray, y: np.ndarray, repeat: float | None, seed: int) -> np.ndarray:
    """Trial ids of one session: recorded order (repeat None) or user-driven with repeat probability `repeat`."""
    trials, y = np.asarray(trials, dtype=np.int64), np.asarray(y)
    if repeat is None or not len(trials):
        return trials.copy()
    if not 0.0 < repeat < 1.0:
        raise ValueError("repeat must lie in (0, 1)")
    rng = np.random.default_rng(condition_seed("order", f"markov{repeat:g}", int(seed), int(trials[0]), len(trials)))
    return _markov(trials, y, float(repeat), rng)
