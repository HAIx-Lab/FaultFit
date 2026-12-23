"""A small synthetic dataset: 10 users, 16 channels, lateralised 10 Hz power, stored like a prepared dataset."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

CHANNELS = ["Fp1", "Fp2", "FC3", "FC4", "C3", "C1", "Cz", "C2", "C4", "T7", "T8", "CP3", "CP4", "Pz", "O1", "O2"]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    from faultfit.config import REAL_FAMILIES
    from faultfit.noise import measure_sessions
    from faultfit.preprocess import inband_power
    d, rng, fs, n = tmp_path_factory.mktemp("data"), np.random.default_rng(0), 256.0, 16
    t, X, y, subject = np.arange(int(5 * fs)) / fs, [], [], []
    for s in range(1, 11):
        labels = rng.permutation(np.repeat([0, 1], n // 2))
        x = 8 * rng.standard_normal((n, 16, len(t))).cumsum(-1) / 20 + 4 * rng.standard_normal((n, 16, len(t)))
        for i, c in enumerate(labels):
            x[i, 4 if c == 0 else 8] += 12 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6))
        X.append(x.astype(np.float32))
        y.append(labels)
        subject.append(np.full(n, s))
    X, y, subject = np.concatenate(X), np.concatenate(y), np.concatenate(subject)
    session, users = np.ones(len(y), int), np.arange(1, 11)
    noise = {f"noise_{f}": (30 * rng.standard_normal((10, 2, 16, len(t)))).astype(np.float32) for f in REAL_FAMILIES}
    np.savez(d / "cho2017.npz", X=X, y=y, subject=subject, session=session, order=np.tile(np.arange(n), 10),
             ch_names=np.array(CHANNELS), fs=np.array(fs), tmin=np.array(-1.0), subjects=users,
             ps=np.stack([inband_power(X[subject == s], fs) for s in users]), **noise)
    (d / "cho2017_sessions.json").write_text(json.dumps(measure_sessions(X, subject, session, fs, CHANNELS, -1.0)))
    np.save(d / "EOG_all_epochs.npy", rng.standard_normal((20, 512)).cumsum(1))
    np.save(d / "EMG_all_epochs.npy", rng.standard_normal((20, 1024)))
    return d


@pytest.fixture(scope="session")
def fold(data_dir):
    from faultfit.folds import load_fold
    return load_fold("cho2017", 0, data_dir, data_dir, n_folds=5)
