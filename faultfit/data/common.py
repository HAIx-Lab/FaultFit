"""Common loader interface: load_subject(root, s) -> SubjectData with raw epochs in microvolts."""
from __future__ import annotations

import importlib
from dataclasses import dataclass

import numpy as np

DATASETS = ("physionet", "cho2017", "lee2019", "bnci2014_001")


@dataclass
class SubjectData:
    X: np.ndarray            # [n, C, T] float32 µV, EPOCH_TMIN..EPOCH_TMAX at fs
    y: np.ndarray            # [n] int64, 0 = left, 1 = right
    session: np.ndarray      # [n] int16
    order: np.ndarray        # [n] int32, recording order within the subject (sessions in order)
    ch_names: list
    fs: float
    noise: dict | None = None   # Cho2017 only: REAL_FAMILIES name -> [2, C, T] float32 µV at fs

    def __post_init__(self):
        n = len(self.X)
        lengths = {"y": len(self.y), "session": len(self.session), "order": len(self.order)}
        if any(v != n for v in lengths.values()) or self.X.ndim != 3 or self.X.shape[1] != len(self.ch_names):
            raise ValueError(f"inconsistent SubjectData: X {self.X.shape}, {lengths}, {len(self.ch_names)} channels")
        for fam, seg in (self.noise or {}).items():
            if seg.shape != (2,) + self.X.shape[1:]:
                raise ValueError(f"noise {fam} shape {seg.shape} != (2,) + {self.X.shape[1:]}")


def check_microvolts(X: np.ndarray, where: str) -> None:
    """Fail loudly when epochs [n, C, T] are not plausibly in µV (e.g. volts, or a scale error of 1e3 or more).

    Measured on linearly detrended epochs: unfiltered recordings (Cho2017's BioSemi data) carry DC offsets and drift
    of 1e4-1e5 µV, which every later stage filters out.
    """
    from scipy.signal import detrend
    med = float(np.median(np.abs(detrend(np.asarray(X, dtype=np.float64), axis=-1))))
    if not 0.05 < med < 5000.0:
        raise ValueError(f"{where}: median |detrended x| = {med:.3g}; expected µV (0.05-5000)")


def get_dataset(name: str):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; known: {DATASETS}")
    return importlib.import_module(f"{__package__}.{name}")
