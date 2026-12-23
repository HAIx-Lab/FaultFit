"""Electrode positions (standard_1005) and Perrin spherical-spline interpolation (as in MNE)."""
from __future__ import annotations

import mne
import numpy as np
from numpy.polynomial import legendre


def fit_sphere(P: np.ndarray):
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    center = sol[:3]
    return center, float(np.sqrt(sol[3] + center @ center))


def _montage_positions() -> dict:
    """MNE >= 1.13 renames standard_1005 -> colin27_1005 (old name removed in 1.14); older MNE lacks the new name."""
    for name in ("colin27_1005", "standard_1005"):
        try:
            return mne.channels.make_standard_montage(name).get_positions()["ch_pos"]
        except ValueError:
            continue
    raise RuntimeError("no 10-05 standard montage available in this MNE version")


def channel_positions(ch_names) -> np.ndarray:
    pos = _montage_positions()
    missing = [c for c in ch_names if c not in pos]
    if missing:
        raise ValueError(f"no standard_1005 position for {missing}")
    P = np.array([pos[c] for c in ch_names], dtype=np.float64)
    center, _ = fit_sphere(P)
    U = P - center
    return U / np.linalg.norm(U, axis=1, keepdims=True)


def rotation_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _g(cosang: np.ndarray, m: int = 4, n_terms: int = 7) -> np.ndarray:
    n = np.arange(1, n_terms + 1, dtype=np.float64)
    factors = (2 * n + 1) / (n ** m * (n + 1) ** m * 4 * np.pi)
    return legendre.legval(cosang, np.r_[0.0, factors])


def spline_matrix(pos_from: np.ndarray, pos_to: np.ndarray, alpha: float = 0.0) -> np.ndarray:
    """alpha: ridge on G, as MNE's _make_interpolation_matrix (1e-5). Without it a 64-channel fit is ill-conditioned."""
    G = _g(np.clip(pos_from @ pos_from.T, -1.0, 1.0)) + alpha * np.eye(len(pos_from))
    Gt = _g(np.clip(pos_to @ pos_from.T, -1.0, 1.0))
    n = len(pos_from)
    C = np.zeros((n + 1, n + 1))
    C[:n, :n] = G
    C[:n, n] = 1.0
    C[n, :n] = 1.0
    Ci = np.linalg.pinv(C)
    return np.c_[Gt, np.ones(len(pos_to))] @ Ci[:, :n]


def artefact_source_positions(ch_names) -> dict | None:
    """{source: unit position} for the EOG / EMG artefact sources of a montage that records NONE of a source group
    (IV-2a: 22 central channels, no Fp, AF or temporal sites). The positions use the same sphere as
    channel_positions(ch_names), so the sources sit where they would on this head. A montage that records at least
    one source of every group gets None: its gains (and every stream built from them) are unchanged."""
    from .config import EMG_SOURCES, EOG_SOURCES
    have = set(ch_names)
    missing = [s for group in (EOG_SOURCES, EMG_SOURCES) if not have & set(group) for s in group]
    if not missing:
        return None
    pos = _montage_positions()
    center, _ = fit_sphere(np.array([pos[c] for c in ch_names], dtype=np.float64))
    out = {}
    for s in dict.fromkeys(missing):
        u = np.asarray(pos[s], dtype=np.float64) - center
        out[s] = u / np.linalg.norm(u)
    return out
