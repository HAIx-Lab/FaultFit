"""Cho2017 (GigaDB 100295; Cho et al. 2017): 50 users, 64 channels, one session. Files: <root>/sNN.mat.

Epochs are demeaned and resampled to 256 Hz; trials that the authors flag as EMG-correlated are dropped. The file stores
the two classes separately, so the recording order across classes is lost: left and right trials are merged in a seeded
random order that keeps each class's own order. The users' own recorded artefacts (blinks, eye movements, jaw clenching,
head movement; two 5-s repetitions each) form the "real artefacts" condition.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
from scipy.signal import resample_poly

from ..config import EPOCH_TMAX, EPOCH_TMIN, SEED
from .common import SubjectData, check_microvolts

EXCLUDED = (29, 34)                                          # discarded by the dataset's authors
SUBJECTS = tuple(s for s in range(1, 53) if s not in EXCLUDED)
FS, FS_CACHE = 512.0, 256.0
CH_NAMES = ["Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1", "C1", "C3", "C5", "T7", "TP7",
            "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7", "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz",
            "Fpz", "Fp2", "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8", "FC6", "FC4", "FC2", "FCz", "Cz",
            "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2", "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2"]
NOISE_ORDER = ("real_blink", "real_eye_ud", "real_eye_lr", "real_jaw", "real_head")  # cell index -> family
_DOWN = int(round(FS / FS_CACHE))
_SEG = int(round(5.0 * FS_CACHE))  # one recorded artefact repetition = one 5-s epoch


def _read(root, s: int):
    path = Path(root) / f"s{s:02d}.mat"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    eeg = scipy.io.loadmat(path, struct_as_record=False, squeeze_me=True,
                           verify_compressed_data_integrity=False)["eeg"]
    if abs(float(eeg.srate) - FS) > 1e-6:
        raise ValueError(f"{path.name}: srate {eeg.srate} != {FS}")
    return path, eeg


def _eeg(x, what: str, path: Path) -> np.ndarray:
    """EEG rows of a channels-first block, demeaned per channel (as MOABB does), resampled to FS_CACHE."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] not in (64, 68):
        raise ValueError(f"{path.name}: {what} has shape {x.shape}; expected [68 or 64, n] channels first")
    x = x[:64]
    return resample_poly(x - x.mean(axis=1, keepdims=True), 1, _DOWN, axis=-1)


def _bad_mi(eeg, path: Path) -> list[set]:
    bt = eeg.bad_trial_indices
    if "bad_trial_idx_mi" not in bt._fieldnames:
        raise ValueError(f"{path.name}: bad_trial_indices has fields {bt._fieldnames}; expected bad_trial_idx_mi")
    cells = np.atleast_1d(np.asarray(bt.bad_trial_idx_mi, dtype=object))
    if len(cells) != 2:
        raise ValueError(f"{path.name}: bad_trial_idx_mi has {len(cells)} cells; expected 2 (left, right)")
    return [{int(i) for i in np.atleast_1d(np.asarray(c, dtype=np.float64)).ravel()} for c in cells]


def _noise(eeg, path: Path) -> dict:
    cells = np.atleast_1d(np.asarray(eeg.noise, dtype=object))
    if len(cells) != len(NOISE_ORDER):
        raise ValueError(f"{path.name}: noise has {len(cells)} cells; expected {len(NOISE_ORDER)}")
    out = {}
    for fam, cell in zip(NOISE_ORDER, cells):
        if isinstance(cell, np.ndarray) and cell.dtype == object:  # two separate repetitions
            reps = [_eeg(r, f"noise/{fam}", path) for r in cell]
        else:                                                    # two repetitions back to back
            x = np.asarray(cell, dtype=np.float64)
            half = x.shape[-1] // 2
            reps = [_eeg(x[:, :half], f"noise/{fam}", path), _eeg(x[:, half:2 * half], f"noise/{fam}", path)]
        if len(reps) != 2 or min(r.shape[1] for r in reps) < _SEG:
            raise ValueError(f"{path.name}: noise/{fam} needs 2 repetitions of >= 5 s, got "
                             f"{[r.shape for r in reps]} at {FS_CACHE} Hz")
        out[fam] = np.stack([r[:, :_SEG] for r in reps]).astype(np.float32)
    return out


def merge_order(n_left: int, n_right: int, s: int) -> np.ndarray:
    """Class label of each stream position: a seeded random merge that keeps each class's own order."""
    return np.random.default_rng([SEED, int(s)]).permutation(np.r_[np.zeros(n_left), np.ones(n_right)]).astype(int)


def load_subject(root, s: int) -> SubjectData:
    path, eeg = _read(root, s)
    onsets = np.flatnonzero(np.asarray(eeg.imagery_event).ravel() == 1)
    n0, n1 = int(round(EPOCH_TMIN * FS_CACHE)), int(round(EPOCH_TMAX * FS_CACHE))
    bad = _bad_mi(eeg, path)
    if max((max(b) for b in bad if b), default=0) > len(onsets):
        raise ValueError(f"{path.name}: bad_trial_idx_mi {[sorted(b) for b in bad]} beyond {len(onsets)} trials")
    kept = []
    for c, key in enumerate(("imagery_left", "imagery_right")):
        raw = getattr(eeg, key)
        if np.asarray(raw).shape[-1] != np.asarray(eeg.imagery_event).size:
            raise ValueError(f"{path.name}: {key} length {np.asarray(raw).shape} != imagery_event length")
        x = _eeg(raw, key, path)
        trials = []
        for k, on in enumerate(onsets):
            if k + 1 in bad[c]:
                continue
            cc = int(round(on / _DOWN))
            a, b = cc + n0, cc + n1
            if a < 0 or b > x.shape[1]:
                raise ValueError(f"{path.name}: {key} trial {k + 1} window [{a}, {b}) outside [0, {x.shape[1]})")
            trials.append(x[:, a:b])
        kept.append(trials)
    y = merge_order(len(kept[0]), len(kept[1]), s)
    queues = [iter(kept[0]), iter(kept[1])]
    X = np.stack([next(queues[c]) for c in y]).astype(np.float32)
    check_microvolts(X, path.name)
    n = len(y)
    return SubjectData(X=X, y=np.asarray(y, np.int64), session=np.ones(n, np.int16),
                       order=np.arange(n, dtype=np.int32), ch_names=list(CH_NAMES), fs=FS_CACHE,
                       noise=_noise(eeg, path))
