"""Label-free measurement of how faulty each real session is; these rates drive the fault model.

Per session: the share of bad channels (PREP-style criteria: amplitude or high-frequency outlier, low correlation,
flat) and the rates and median SNRs of eye, muscle and jump artefacts in the decoder's 0-3 s window.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import rankdata

from .config import CROP, EMG_SOURCES, FILTER_ORDER
from .preprocess import bandpass_sos

BAD_Z, LOW_CORR, FLAT_FRAC, TRIAL_Z, JUMP_SD = 5.0, 0.4, 0.1, 4.0, 10.0
EYE_K = 3.0                      # an eye event: largest frontal / median central peak-to-peak (1-6 Hz) above this
EYE_BAND = (1.0, 6.0)
FRONTAL = ("FP1", "FP2", "FPZ", "AF7", "AF8", "AF3", "AF4", "AFZ")
CENTRAL = ("C3", "C1", "CZ", "C2", "C4", "FC3", "FC1", "FCZ", "FC2", "FC4", "CP3", "CP1", "CPZ", "CP2", "CP4")
RATE_KEYS = ("bad_frac", "eye_rate", "muscle_rate", "jump_rate")


def channel_index(ch_names, wanted, good=None) -> np.ndarray:
    """Indices of `wanted` channels (case-insensitive) that are good."""
    wanted = {w.upper() for w in wanted}
    keep = np.ones(len(ch_names), bool) if good is None else np.asarray(good, bool)
    return np.array([i for i, c in enumerate(ch_names) if str(c).upper() in wanted and keep[i]], dtype=np.int64)


def eye_ratio(X, fs, ch_names, tmin, good=None) -> np.ndarray:
    """[n] max frontal / median central peak-to-peak at 1-6 Hz in the crop window; NaN if a group is missing."""
    X = np.asarray(X, dtype=np.float64)
    front, central = channel_index(ch_names, FRONTAL, good), channel_index(ch_names, CENTRAL, good)
    if not len(front) or not len(central):
        return np.full(len(X), np.nan)
    i0, i1 = int(round((CROP[0] - tmin) * fs)), int(round((CROP[1] - tmin) * fs))
    sos = butter(FILTER_ORDER, (EYE_BAND[0], min(EYE_BAND[1], 0.45 * fs)), btype="bandpass", fs=fs, output="sos")
    p2p = np.ptp(sosfiltfilt(sos, X[:, np.r_[front, central]], axis=-1)[..., i0:i1], axis=-1)
    f, c = p2p[:, :len(front)], p2p[:, len(front):]
    return f.max(axis=1) / np.maximum(np.median(c, axis=1), 1e-300)


def _robust_z(v, axis=-1):
    med = np.median(v, axis=axis, keepdims=True)
    return (v - med) / np.maximum(1.4826 * np.median(np.abs(v - med), axis=axis, keepdims=True), 1e-12)


def _band(X, fs, lo, hi):
    return sosfiltfilt(butter(FILTER_ORDER, (lo, min(hi, 0.45 * fs)), btype="bandpass", fs=fs, output="sos"), X, axis=-1)


def _snr(power, mask, chans) -> list:
    """In-band SNR (dB) of each flagged trial at its most-affected channel, against the median unflagged trial."""
    if not mask.any() or mask.all() or not len(chans):
        return []
    ref = np.median(power[~mask], axis=0)
    excess = power[mask][:, chans] - ref[chans]
    best = excess.argmax(axis=1)
    out = []
    for row, c in enumerate(best):
        if excess[row, c] > 0:
            out.append(float(10.0 * np.log10(max(ref[chans[c]], 1e-20) / excess[row, c])))
    return out


def session_noise(X, fs, ch_names, tmin, eye_k: float = EYE_K) -> dict:
    """One session [n, C, T] in microvolts -> share of bad channels, artefact rates and artefact SNRs (no labels)."""
    X = np.asarray(X, dtype=np.float64)
    n, C, _ = X.shape
    i0, i1 = int(round((CROP[0] - tmin) * fs)), int(round((CROP[1] - tmin) * fs))
    Y = sosfiltfilt(bandpass_sos(fs), X, axis=-1)[..., i0:i1]
    amp_trial = Y.std(axis=-1)
    amp = np.median(amp_trial, axis=0)
    typical = max(float(np.median(amp)), 1e-12)
    flat = amp < FLAT_FRAC * typical
    deviant = _robust_z(amp) > BAD_Z
    hf = np.median(_band(X, fs, 45.0, 70.0)[..., i0:i1].std(axis=-1), axis=0) / np.maximum(amp, 1e-12)
    noisy = _robust_z(hf) > BAD_Z
    best_r = np.zeros((n, C))
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in range(n):
            r = np.abs(np.nan_to_num(np.corrcoef(Y[t])))
            np.fill_diagonal(r, 0.0)
            best_r[t] = r.max(axis=0)
    uncorrelated = np.median(best_r, axis=0) < LOW_CORR
    bad = flat | deviant | noisy | uncorrelated

    good = ~bad
    power = (Y ** 2).mean(axis=-1)
    frontal, muscle = channel_index(ch_names, FRONTAL, good), channel_index(ch_names, EMG_SOURCES, good)
    ratio = eye_ratio(X, fs, ch_names, tmin, good)       # NaN when not measurable
    eye_ok = bool(np.isfinite(ratio).any())
    eye = np.nan_to_num(ratio, nan=0.0) > eye_k
    emg = np.zeros(n, bool)
    if len(muscle):
        log_p = np.log(np.maximum((_band(X[:, muscle], fs, 20.0, 45.0)[..., i0:i1] ** 2).mean(axis=-1), 1e-20))
        emg = (_robust_z(log_p, axis=0) > TRIAL_Z).any(axis=1)
    jump = np.zeros(n, bool)
    all_good = np.flatnonzero(good)
    if len(all_good):
        d = np.abs(np.diff(_band(X[:, all_good], fs, 1.0, 45.0)[..., i0:i1], axis=-1))
        sd = np.maximum(1.4826 * np.median(d, axis=(0, 2)), 1e-12)
        jump = (d.max(axis=-1) > JUMP_SD * sd).any(axis=1)
    return {"bad_frac": float(bad.mean()), "eye_rate": float(eye.mean()) if eye_ok else None,
            "muscle_rate": float(emg.mean()) if len(muscle) else None, "jump_rate": float(jump.mean()),
            "eye_snr": _snr(power, eye, frontal), "muscle_snr": _snr(power, emg, muscle),
            "jump_snr": _snr(power, jump, all_good)}


def _median(v) -> float:
    v = [float(x) for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def measure_sessions(X, subject, session, fs, ch_names, tmin) -> list[dict]:
    """One row per (subject, session). Rates that cannot be measured (no frontal or muscle channels) are NaN."""
    rows = []
    for s, se in sorted(set(zip(np.asarray(subject).tolist(), np.asarray(session).tolist()))):
        r = session_noise(X[(subject == s) & (session == se)], fs, ch_names, tmin)
        rate = lambda k: float("nan") if r[k] is None else float(r[k])
        rows.append({"subject": int(s), "session": int(se), "bad_frac": float(r["bad_frac"]),
                     "eye_rate": rate("eye_rate"), "muscle_rate": rate("muscle_rate"), "jump_rate": rate("jump_rate"),
                     "eye_snr_db": _median(r["eye_snr"]), "muscle_snr_db": _median(r["muscle_snr"]),
                     "jump_snr_db": _median(r["jump_snr"])})
    return rows


def severity(rows) -> np.ndarray:
    """[n] in [0, 1]: the mean percentile rank of bad_frac and the three event rates within these rows (NaN ranks 0.5)."""
    M = np.array([[float(r[k]) if r.get(k) is not None else np.nan for k in RATE_KEYS] for r in rows], dtype=float)
    ranks = np.full(M.shape, 0.5)
    for j in range(M.shape[1]):
        fin = np.isfinite(M[:, j])
        if fin.sum() > 1:
            ranks[fin, j] = (rankdata(M[fin, j]) - 1.0) / (fin.sum() - 1.0)
    return ranks.mean(axis=1)
