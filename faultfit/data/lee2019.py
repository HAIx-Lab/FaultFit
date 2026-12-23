"""Lee2019 / OpenBMI (GigaDB 100542; Lee et al. 2019): 54 users, 62 channels, two sessions (training phase).

Files: <root>/session{S}/s{N}/sess{SS}_subj{NN}_EEG_MI.mat. Resampled to 250 Hz; each session is its own stream.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
from scipy.signal import resample_poly

from ..config import EPOCH_TMAX, EPOCH_TMIN
from .common import SubjectData, check_microvolts

SUBJECTS, SESSIONS = tuple(range(1, 55)), (1, 2)
FS, FS_CACHE = 1000.0, 250.0
N_EEG = 62
_DOWN = int(round(FS / FS_CACHE))
LABEL = {2: 0, 1: 1}  # y_dec -> label: 2 = left -> 0, 1 = right -> 1


def mat_path(root, s: int, session: int) -> Path:
    return Path(root) / f"session{session}" / f"s{s}" / f"sess{session:02d}_subj{s:02d}_EEG_MI.mat"


def _read(root, s: int, session: int):
    path = mat_path(root, s, session)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    m = scipy.io.loadmat(path, struct_as_record=False, squeeze_me=True,
                         variable_names=["EEG_MI_train"])["EEG_MI_train"]
    if abs(float(m.fs) - FS) > 1e-6:
        raise ValueError(f"{path.name}: fs {m.fs} != {FS}")
    chan = [str(c) for c in np.atleast_1d(m.chan)]
    if len(chan) != N_EEG:
        raise ValueError(f"{path.name}: chan has {len(chan)} names; expected {N_EEG}")
    return path, m, chan


def _eeg(x, what: str, path: Path) -> np.ndarray:
    """Time x channels -> channels x time, demeaned per channel, resampled to FS_CACHE."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != N_EEG or x.shape[0] <= x.shape[1]:
        raise ValueError(f"{path.name}: {what} has shape {x.shape}; expected [time, {N_EEG}] orientation")
    x = x.T
    return resample_poly(x - x.mean(axis=1, keepdims=True), 1, _DOWN, axis=-1)


def _check_classes(m, path: Path) -> None:
    rows = np.asarray(getattr(m, "class"), dtype=object).reshape(-1, 2)
    found = {int(float(str(a))): str(b).strip().lower() for a, b in rows}
    if "right" not in found.get(1, "") or "left" not in found.get(2, ""):
        raise ValueError(f"{path.name}: class mapping {found}; expected 1 = right, 2 = left")


def load_subject(root, s: int, sessions=SESSIONS) -> SubjectData:
    n0, n1 = int(round(EPOCH_TMIN * FS_CACHE)), int(round(EPOCH_TMAX * FS_CACHE))
    X, y, sess, ch = [], [], [], None
    for se in sessions:
        path, m, chan = _read(root, s, se)
        if ch is None:
            ch = chan
        elif chan != ch:
            raise ValueError(f"{path.name}: channel order differs from session {sessions[0]}")
        _check_classes(m, path)
        x = _eeg(m.x, "x", path)
        y_dec = np.atleast_1d(np.asarray(m.y_dec)).astype(int)
        onsets = np.atleast_1d(np.asarray(m.t)).astype(np.int64)
        if len(y_dec) != len(onsets) or not set(y_dec.tolist()) <= set(LABEL):
            raise ValueError(f"{path.name}: y_dec {sorted(set(y_dec.tolist()))} / t {len(onsets)} mismatch")
        for k in np.argsort(onsets, kind="stable"):
            c = int(round(onsets[k] / _DOWN))
            a, b = c + n0, c + n1
            if a < 0 or b > x.shape[1]:
                raise ValueError(f"{path.name}: trial {k + 1} window [{a}, {b}) outside [0, {x.shape[1]})")
            X.append(x[:, a:b])
            y.append(LABEL[int(y_dec[k])])
            sess.append(se)
    n = len(y)
    X = np.stack(X).astype(np.float32)
    check_microvolts(X, f"lee2019 s{s}")
    return SubjectData(X=X, y=np.asarray(y, np.int64),
                       session=np.asarray(sess, np.int16), order=np.arange(n, dtype=np.int32), ch_names=ch,
                       fs=FS_CACHE)
