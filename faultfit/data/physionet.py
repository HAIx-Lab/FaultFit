"""PhysioNet EEG Motor Movement/Imagery (EEGMMIDB): imagined left vs right fist, runs 4, 8 and 12. Development data."""
from __future__ import annotations

from pathlib import Path

import mne
import numpy as np

from ..config import EPOCH_TMAX, EPOCH_TMIN
from .common import SubjectData

EXCLUDED = (88, 89, 92, 100, 104, 106)                       # irregular timing or sampling rate
SUBJECTS = tuple(s for s in range(1, 110) if s not in EXCLUDED)
RUNS = (4, 8, 12)
LABELS = {"T1": 0, "T2": 1}                                  # left, right
FS = 160.0


def find_edf(root, subject: int, run: int) -> Path:
    name = f"S{subject:03d}R{run:02d}.edf"
    direct = Path(root) / f"S{subject:03d}" / name
    if direct.exists():
        return direct
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def _read_raw(path: Path):
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    mne.datasets.eegbci.standardize(raw)
    if abs(raw.info["sfreq"] - FS) > 1e-6:
        raise ValueError(f"{path.name}: sfreq {raw.info['sfreq']} != {FS}")
    return raw


def epochs_from_raw(raw, label_map: dict, tmin: float = EPOCH_TMIN, tmax: float = EPOCH_TMAX):
    fs = raw.info["sfreq"]
    data = raw.get_data(picks="eeg") * 1e6  # V -> µV
    n0, n1 = int(round(tmin * fs)), int(round(tmax * fs))
    X, y = [], []
    for onset, desc in zip(raw.annotations.onset, raw.annotations.description):
        if desc not in label_map:
            continue
        c = int(round(onset * fs))
        a, b = c + n0, c + n1
        if a < 0 or b > data.shape[1]:
            continue
        X.append(data[:, a:b])
        y.append(label_map[desc])
    if not X:
        return np.zeros((0, data.shape[0], n1 - n0), np.float32), np.zeros(0, np.int64)
    return np.stack(X).astype(np.float32), np.asarray(y, dtype=np.int64)


def load_subject(root, subject: int) -> SubjectData:
    Xs, ys, ch_names = [], [], None
    for run in RUNS:
        raw = _read_raw(find_edf(root, subject, run))
        names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
        if ch_names is None:
            ch_names = names
        elif names != ch_names:
            raise ValueError(f"S{subject:03d} run {run}: channel order differs from earlier runs")
        X, y = epochs_from_raw(raw, LABELS)
        Xs.append(X)
        ys.append(y)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    return SubjectData(X=X, y=y, session=np.ones(len(y), np.int16), order=np.arange(len(y), dtype=np.int32),
                       ch_names=ch_names, fs=FS)
