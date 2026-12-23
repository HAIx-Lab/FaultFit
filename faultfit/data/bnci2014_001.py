"""BCI Competition IV-2a (BNCI 2014-001): 9 users, 22 channels, two sessions, left vs right hand only.

Files: <root>/A{SS}{T|E}.mat (BNCI Horizon 2020). The cue appears 2 s after the trial start; epochs are relative to it.
NaN samples are interpolated linearly and counted in NAN_NOTES.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io

from ..config import EPOCH_TMAX, EPOCH_TMIN
from .common import SubjectData, check_microvolts

SUBJECTS = tuple(range(1, 10))
SESSIONS = ("T", "E")
SESSION_ID = {"T": 1, "E": 2}
FS = FS_CACHE = 250.0
CUE_DELAY = 2.0                      # s from trial start to cue
EEG_CHANNELS = ("Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz",
                "CP2", "CP4", "P1", "Pz", "P2", "POz")
N_EEG = len(EEG_CHANNELS)
LABEL = {1: 0, 2: 1}                 # left hand -> 0, right hand -> 1
NAN_NOTES: dict = {}


def mat_path(root, s: int, session: str) -> Path:
    return Path(root) / f"A{s:02d}{session}.mat"


def _runs(root, s: int, session: str) -> list:
    path = mat_path(root, s, session)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    data = scipy.io.loadmat(path, struct_as_record=False, squeeze_me=True)["data"]
    runs = list(np.atleast_1d(data))
    for r in runs:
        if abs(float(r.fs) - FS) > 1e-6:
            raise ValueError(f"{path.name}: fs {r.fs} != {FS}")
        if np.asarray(r.X).ndim != 2 or np.asarray(r.X).shape[1] < N_EEG:
            raise ValueError(f"{path.name}: X has shape {np.asarray(r.X).shape}; expected [time, >= {N_EEG}]")
    return runs


def _eeg(X, key) -> np.ndarray:
    """[time, >=22] -> [22, time] float64, NaN samples linearly interpolated per channel (counted in NAN_NOTES)."""
    x = np.asarray(X, dtype=np.float64)[:, :N_EEG].T.copy()
    bad = ~np.isfinite(x)
    if bad.any():
        NAN_NOTES[key] = NAN_NOTES.get(key, 0) + int(bad.any(axis=0).sum())
        t = np.arange(x.shape[1])
        for c in np.flatnonzero(bad.any(axis=1)):
            ok = ~bad[c]
            x[c, bad[c]] = np.interp(t[bad[c]], t[ok], x[c, ok]) if ok.any() else 0.0
    return x


def _trials(r) -> np.ndarray:
    return np.atleast_1d(np.asarray(r.trial)).astype(np.int64).reshape(-1)


def load_subject(root, s: int, sessions=SESSIONS) -> SubjectData:
    n0, n1 = int(round(EPOCH_TMIN * FS)), int(round(EPOCH_TMAX * FS))
    X, y, sess = [], [], []
    for se in sessions:
        key = (s, SESSION_ID[se])
        NAN_NOTES.pop(key, None)
        for r in _runs(root, s, se):
            onsets = _trials(r)
            if onsets.size == 0:
                continue
            labels = np.atleast_1d(np.asarray(r.y)).astype(int).reshape(-1)
            if len(labels) != len(onsets):
                raise ValueError(f"A{s:02d}{se}: {len(labels)} labels for {len(onsets)} trials")
            x = _eeg(r.X, key)
            for k in np.argsort(onsets, kind="stable"):
                if int(labels[k]) not in LABEL:
                    continue
                cue = int(onsets[k]) - 1 + int(round(CUE_DELAY * FS))
                a, b = cue + n0, cue + n1
                if a < 0 or b > x.shape[1]:
                    raise ValueError(f"A{s:02d}{se}: trial {k + 1} window [{a}, {b}) outside [0, {x.shape[1]})")
                X.append(x[:, a:b])
                y.append(LABEL[int(labels[k])])
                sess.append(SESSION_ID[se])
    X = np.stack(X).astype(np.float32)
    check_microvolts(X, f"bnci2014_001 s{s}")
    n = len(y)
    return SubjectData(X=X, y=np.asarray(y, np.int64), session=np.asarray(sess, np.int16),
                       order=np.arange(n, dtype=np.int32), ch_names=list(EEG_CHANNELS), fs=FS_CACHE)
