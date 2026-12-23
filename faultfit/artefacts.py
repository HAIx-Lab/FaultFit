"""EEGdenoiseNet artefact pools (Zhang et al. 2021): EOG at 256 Hz, EMG at 512 Hz, 2-s segments.

Files are expected at <dir>/EOG_all_epochs.npy and <dir>/EMG_all_epochs.npy
(github.com/ncclabsustech/EEGdenoiseNet, branch master, folder data/).
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

EOG_FILE, EOG_FS = "EOG_all_epochs.npy", 256
EMG_FILE, EMG_FS = "EMG_all_epochs.npy", 512


def _resample(a: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    r = Fraction(fs_out).limit_denominator(1000) / Fraction(fs_in).limit_denominator(1000)
    return resample_poly(np.asarray(a, dtype=np.float64), r.numerator, r.denominator, axis=-1).astype(np.float32)


def load_eegdenoisenet(directory, fs_out: float, seed: int) -> dict:
    d = Path(directory)
    for name in (EOG_FILE, EMG_FILE):
        if not (d / name).exists():
            raise FileNotFoundError(f"{d / name} missing - download EEGdenoiseNet data (see README)")
    rng = np.random.default_rng([seed, 4242])
    out = {}
    for kind, name, fs in (("eog", EOG_FILE, EOG_FS), ("emg", EMG_FILE, EMG_FS)):
        a = _resample(np.load(d / name), fs, fs_out)
        idx = rng.permutation(len(a))
        half = len(a) // 2
        out[f"{kind}_train"], out[f"{kind}_test"] = a[idx[:half]], a[idx[half:]]
    return out
