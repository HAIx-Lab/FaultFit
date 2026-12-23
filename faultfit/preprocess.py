"""Preprocessing (band-pass 4-38 Hz, resample to 128 Hz, crop 0-3 s) and in-band power."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .config import BAND, CROP, EPOCH_TMIN, FILTER_ORDER, FS_MODEL


class Preprocess:
    """Raw epoch(s) [..., C, T] in microvolts -> [..., C, 384] float32 (before scaling)."""

    def __init__(self, fs_in, fs_out=FS_MODEL, band=BAND, tmin=EPOCH_TMIN, crop=CROP, order=FILTER_ORDER):
        self.fs_in = float(fs_in)
        self.fs_out = int(fs_out)
        self.sos = butter(order, band, btype="bandpass", fs=self.fs_in, output="sos")
        ratio = Fraction(self.fs_out) / Fraction(self.fs_in).limit_denominator(1000)
        self.up, self.down = ratio.numerator, ratio.denominator
        self.i0 = int(round((crop[0] - tmin) * self.fs_out))
        self.n = int(round((crop[1] - crop[0]) * self.fs_out))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = sosfiltfilt(self.sos, x, axis=-1)
        y = resample_poly(y, self.up, self.down, axis=-1)
        out = y[..., self.i0:self.i0 + self.n]
        if out.shape[-1] != self.n:
            raise ValueError(f"epoch too short for crop: got {out.shape[-1]} samples, need {self.n}")
        return np.ascontiguousarray(out, dtype=np.float32)


def bandpass_sos(fs, band=BAND, order=FILTER_ORDER):
    return butter(order, band, btype="bandpass", fs=fs, output="sos")


def inband_power(X: np.ndarray, fs: float) -> np.ndarray:
    """Mean 4-38 Hz power per channel over trials and time. X: [n, C, T] µV -> [C]."""
    Y = sosfiltfilt(bandpass_sos(fs), np.asarray(X, dtype=np.float64), axis=-1)
    return (Y ** 2).mean(axis=(0, 2))
