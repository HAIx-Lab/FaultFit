"""Prepared recordings, subject-wise folds, and everything one fold needs for training and evaluation.

Only the fold's training users set the amplitude scale, the alignment used in training and the fault rates of training
sessions. Test users contribute nothing before their own trials arrive.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .align import inv_sqrt, reference
from .artefacts import load_eegdenoisenet
from .config import N_FOLDS, REAL_FAMILIES, SEED, VAL_FRACTION
from .corruptions import CorruptionContext
from .data import get_dataset
from .montage import artefact_source_positions, channel_positions
from .noise import measure_sessions
from .preprocess import Preprocess, inband_power

FIT, VAL, TEST = 0, 1, 2
SETTINGS = Path(__file__).resolve().parent.parent / "settings"


def prepare_dataset(name: str, root, out_dir, subjects=None) -> Path:
    """Read the original files once; write <out_dir>/<name>.npz (raw epochs) and <name>_sessions.json (fault rates)."""
    ds, out_dir = get_dataset(name), Path(out_dir)
    X, y, subj, sess, order, ps, noise, ch, fs = [], [], [], [], [], [], {}, None, None
    subjects = list(subjects or ds.SUBJECTS)
    for s in subjects:
        d = ds.load_subject(root, s)
        if ch is None:
            ch, fs = d.ch_names, float(d.fs)
        elif d.ch_names != ch:
            raise ValueError(f"{name} subject {s}: channel order differs from subject {subjects[0]}")
        X.append(d.X)
        y.append(d.y)
        subj.append(np.full(len(d.y), s, np.int64))
        sess.append(d.session.astype(np.int64))
        order.append(d.order.astype(np.int64))
        ps.append(inband_power(d.X, fs))
        for fam in (REAL_FAMILIES if d.noise is not None else ()):
            noise.setdefault(f"noise_{fam}", []).append(d.noise[fam])
        print(f"[prepare] {name} subject {s}: {len(d.y)} trials", flush=True)
    arrays = {"X": np.concatenate(X), "y": np.concatenate(y), "subject": np.concatenate(subj),
              "session": np.concatenate(sess), "order": np.concatenate(order), "ch_names": np.array(ch),
              "fs": np.array(fs), "tmin": np.array(-1.0), "subjects": np.array(subjects), "ps": np.stack(ps),
              **{k: np.stack(v).astype(np.float32) for k, v in noise.items()}}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.npz"
    np.savez(path, **arrays)
    rows = measure_sessions(arrays["X"], arrays["subject"], arrays["session"], fs, ch, -1.0)
    (out_dir / f"{name}_sessions.json").write_text(json.dumps(rows, indent=1))
    return path


def make_folds(subjects, n_folds: int, seed: int = SEED) -> list[dict]:
    """[{"test", "val", "fit"}] user lists: a seeded partition into test folds; 10% of the rest validate."""
    subjects = np.unique(np.asarray(subjects))
    perm = np.random.default_rng(seed).permutation(subjects)
    folds = []
    for f, a in enumerate(np.array_split(perm, n_folds)):
        test = sorted(int(s) for s in a)
        train = np.array(sorted(set(subjects.tolist()) - set(test)))
        n_val = max(1, int(round(VAL_FRACTION * len(train))))
        val = sorted(int(s) for s in np.random.default_rng([seed, f]).choice(train, n_val, replace=False))
        folds.append({"test": test, "val": val, "fit": sorted(set(train.tolist()) - set(val))})
    return folds


@dataclass
class Fold:
    X: np.ndarray                  # [n, C, T] raw epochs (microvolts)
    y: np.ndarray                  # [n] 0 = left, 1 = right (never given to a test-time method)
    subject: np.ndarray            # [n]
    order: np.ndarray              # [n] recording order within the user
    stream: np.ndarray             # [n] index into keys
    keys: np.ndarray               # [S, 2] (subject, session)
    role: np.ndarray               # [S] FIT, VAL or TEST
    W: np.ndarray                  # [S, C, C] offline-EA whitener of FIT and VAL sessions (identity for TEST)
    R: np.ndarray                  # [S, C, C] covariance reference of FIT sessions
    scale: float                   # one amplitude scale, from the FIT users
    pre: Preprocess
    ps: dict                       # {subject: [C] clean in-band power}
    train_ctx: CorruptionContext   # artefact segments of training and validation
    eval_ctx: CorruptionContext    # artefact segments of evaluation (disjoint)
    fit_rows: list                 # measured fault rates of the FIT users' sessions
    all_rows: list                 # ... of every session of the dataset (label-free; test profiles)
    ch_names: list

    def trials(self, *roles) -> np.ndarray:
        return np.flatnonzero(np.isin(self.role[self.stream], roles))

    def streams(self, role: int) -> dict:
        """{stream: trial ids in recorded order}."""
        out = {}
        for k in np.flatnonzero(self.role == role):
            idx = np.flatnonzero(self.stream == k)
            out[int(k)] = idx[np.argsort(self.order[idx], kind="stable")]
        return out

    def prep(self, x) -> np.ndarray:
        return np.ascontiguousarray(self.pre(x) / self.scale, dtype=np.float32)


def _fit_scale(pre: Preprocess, X, trials, chunk: int = 256) -> float:
    """The median over channels of the preprocessed standard deviation of the FIT users' trials."""
    s1 = s2 = 0.0
    n = 0
    for i in range(0, len(trials), chunk):
        y = pre(X[trials[i:i + chunk]]).astype(np.float64)
        s1 = s1 + y.sum(axis=(0, 2))
        s2 = s2 + (y ** 2).sum(axis=(0, 2))
        n += y.shape[0] * y.shape[2]
    return float(np.median(np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0))))


def load_fold(name: str, fold: int, data_dir, eegdenoisenet_dir, n_folds: int | None = None,
              published_rows: bool = False) -> Fold:
    """published_rows: use the fault rates in settings/session_rates (identical to the ones prepare_dataset measures)."""
    data_dir = Path(data_dir)
    with np.load(data_dir / f"{name}.npz") as z:
        d = {k: z[k] for k in z.files}
    subj, sess = d["subject"].astype(np.int64), d["session"].astype(np.int64)
    ch, fs, tmin = [str(c) for c in d["ch_names"]], float(d["fs"]), float(d["tmin"])
    users = make_folds(subj, n_folds or N_FOLDS[name])[fold]
    keys = np.array(sorted(set(zip(subj.tolist(), sess.tolist()))), dtype=np.int64)
    index = {tuple(k): i for i, k in enumerate(keys.tolist())}
    stream = np.array([index[a, b] for a, b in zip(subj.tolist(), sess.tolist())], dtype=np.int64)
    role = np.full(len(keys), TEST, np.int8)
    role[np.isin(keys[:, 0], users["val"])] = VAL
    role[np.isin(keys[:, 0], users["fit"])] = FIT

    pre = Preprocess(fs, tmin=tmin)
    scale = _fit_scale(pre, d["X"], np.flatnonzero(np.isin(subj, users["fit"])))
    C = len(ch)
    W, R = np.tile(np.eye(C), (len(keys), 1, 1)), np.zeros((len(keys), C, C))
    for k in np.flatnonzero(role != TEST):
        Rk = reference(pre(d["X"][np.flatnonzero(stream == k)]).astype(np.float64) / scale)
        W[k] = inv_sqrt(Rk)
        if role[k] == FIT:
            R[k] = Rk

    pools = load_eegdenoisenet(eegdenoisenet_dir, fs, SEED)
    emg, mid = pools["emg_test"], len(pools["emg_test"]) // 2
    real = ({int(s): {fam: d[f"noise_{fam}"][i] for fam in REAL_FAMILIES} for i, s in enumerate(d["subjects"])}
            if f"noise_{REAL_FAMILIES[0]}" in d else None)
    common = dict(fs=fs, ch_names=ch, pos=channel_positions(ch), tmin=tmin, real_pools=real,
                  source_pos=artefact_source_positions(ch))
    rows_file = (SETTINGS / "session_rates" / f"{name}.json") if published_rows else data_dir / f"{name}_sessions.json"
    rows = json.loads(rows_file.read_text())
    fit = set(users["fit"])
    return Fold(X=d["X"], y=d["y"].astype(np.int64), subject=subj, order=d["order"].astype(np.int64), stream=stream,
                keys=keys, role=role, W=W, R=R, scale=scale, pre=pre,
                ps={int(s): d["ps"][i] for i, s in enumerate(d["subjects"])},
                train_ctx=CorruptionContext(eog_pool=pools["eog_train"], emg_pool=emg[:mid], **common),
                eval_ctx=CorruptionContext(eog_pool=pools["eog_test"], emg_pool=emg[mid:], **common),
                fit_rows=[r for r in rows if int(r["subject"]) in fit], all_rows=rows, ch_names=ch)
