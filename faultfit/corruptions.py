"""Building blocks of the fault model: noise, artefacts and field spread on one raw epoch x [C, T] (microvolts).

SNRs are in-band (4-38 Hz) power ratios against the subject's clean in-band power ps [C]. Spatial artefacts (eye,
muscle) meet their SNR at the source.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import sosfiltfilt

from .config import EMG_SOURCES, EOG_SOURCES, EPOCH_TMIN, GAIN_LENGTH_M, HEAD_RADIUS_M, SEVERITY
from .montage import rotation_z, spline_matrix
from .preprocess import bandpass_sos

SPLINE_ALPHA = 1e-5  # ridge of the spherical-spline fit (MNE's default)


@dataclass
class CorruptionContext:
    fs: float
    ch_names: list
    pos: np.ndarray
    tmin: float = EPOCH_TMIN
    eog_pool: np.ndarray | None = None
    emg_pool: np.ndarray | None = None
    real_pools: dict | None = None  # Cho2017: {subject: {REAL_FAMILIES name: [2, C, T] µV}}
    source_pos: dict | None = None  # {name: unit position} of artefact sources that the montage does not record
    _splines: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.ch_names = [str(c) for c in self.ch_names]
        self.sos = bandpass_sos(self.fs)
        self.idx = {c: i for i, c in enumerate(self.ch_names)}

    def gains(self, sources) -> np.ndarray:
        """Each channel's gain from its nearest source; a source without an electrode radiates from source_pos."""
        extra = self.source_pos or {}
        P = [self.pos[self.idx[c]] if c in self.idx else np.asarray(extra[c]) for c in sources
             if c in self.idx or c in extra]
        if not P:
            raise ValueError(f"none of the source channels {sources} are present")
        d = HEAD_RADIUS_M * np.linalg.norm(self.pos[:, None, :] - np.stack(P)[None], axis=-1)
        return np.exp(-d / GAIN_LENGTH_M).max(axis=1)

    def rotation_matrix(self, deg: float) -> np.ndarray:
        if deg not in self._splines:
            # identity plus the change of the regularised spline field between the rotated and the original positions:
            # exact at 0 degrees, bounded on 64 channels (an unregularised fit amplified noise ~55x at 5 degrees)
            S = lambda P: spline_matrix(self.pos, P, alpha=SPLINE_ALPHA)
            self._splines[deg] = np.eye(len(self.pos)) + S(self.pos @ rotation_z(np.deg2rad(deg)).T) - S(self.pos)
        return self._splines[deg]


def _scale_to_snr(noise, ps, snr_db, sos, ref=None):
    pn = np.maximum((sosfiltfilt(sos, noise, axis=-1) ** 2).mean(axis=-1), 1e-20)
    target = np.asarray(ps, dtype=np.float64) / (10.0 ** (snr_db / 10.0))
    if ref is None:
        return noise * np.sqrt(target / pn)[:, None]
    return noise * np.sqrt(target[ref] / pn[ref])


def _pink(rng, C, T):
    F = np.fft.rfft(rng.standard_normal((C, T)), axis=-1)
    f = np.arange(F.shape[-1], dtype=np.float64)
    f[0] = 1.0
    return np.fft.irfft(F / np.sqrt(f)[None, :], n=T, axis=-1)


def _source(pool, T, rng, fs):
    """Concatenate random pool segments to length T with 0.1-s linear crossfades."""
    fade = max(1, int(0.1 * fs))
    if pool.shape[1] <= 2 * fade:
        raise ValueError("artefact segments are too short for the crossfade")
    out = np.zeros(T)
    pos = 0
    while pos < T:
        seg = np.asarray(pool[rng.integers(len(pool))], dtype=np.float64)
        if pos == 0:
            n = min(len(seg), T)
            out[:n] = seg[:n]
            pos = n
            continue
        start = pos - fade
        n = min(len(seg), T - start)
        k = min(fade, n)
        ramp = np.linspace(0.0, 1.0, k)
        out[start:start + k] = out[start:start + k] * (1 - ramp) + seg[:k] * ramp
        out[start + k:start + n] = seg[k:n]
        pos = start + n
    return out


def _pick(C, k, rng):
    return rng.choice(C, size=min(C, k), replace=False)


def recorded(y, family, snr_db, rng, ctx: CorruptionContext, ps, subject) -> np.ndarray:
    """Add one of the subject's own two recorded artefact segments (Cho2017), demeaned; the SNR is met at its
    most-affected channel."""
    if ctx.real_pools is None or subject is None or int(subject) not in ctx.real_pools:
        raise ValueError(f"{family}: no recorded artefacts for subject {subject}")
    y = np.asarray(y, dtype=np.float64)
    seg = np.asarray(ctx.real_pools[int(subject)][family][int(rng.integers(2))], dtype=np.float64)
    if seg.shape != y.shape:
        raise ValueError(f"{family}: segment shape {seg.shape} != epoch shape {y.shape}")
    seg = seg - seg.mean(axis=1, keepdims=True)
    ref = int(np.argmax((sosfiltfilt(ctx.sos, seg, axis=-1) ** 2).mean(axis=-1)))
    return y + _scale_to_snr(seg, ps, float(snr_db), ctx.sos, ref=ref)


def corrupt(x, family, level, rng, ctx: CorruptionContext, ps) -> np.ndarray:
    """A corruption of config.SEVERITY at level 1-5; family None or level 0 returns the epoch unchanged."""
    if family is None or level == 0:
        return np.asarray(x, dtype=np.float32)
    return corrupt_at(x, family, SEVERITY[family][level - 1], rng, ctx, ps)


def corrupt_at(x, family, p, rng, ctx: CorruptionContext, ps) -> np.ndarray:
    """Add one corruption of strength p to a raw epoch x [C, T]: dB for SNR families, a share of channels for
    badchan/dropout, a multiplier for gain/pops. ps [C] is the subject's clean in-band power."""
    y = np.array(x, dtype=np.float64, copy=True)
    C, T = y.shape
    rms = np.sqrt(np.maximum(np.asarray(ps, dtype=np.float64), 0.0))
    t = np.arange(T) / ctx.fs + ctx.tmin
    if family == "white":
        y += _scale_to_snr(rng.standard_normal((C, T)), ps, p, ctx.sos)
    elif family in ("eog", "emg"):
        pool = ctx.eog_pool if family == "eog" else ctx.emg_pool
        if pool is None:
            raise ValueError(f"{family} artefact pool not loaded")
        g = ctx.gains(EOG_SOURCES if family == "eog" else EMG_SOURCES)
        n = g[:, None] * _source(pool, T, rng, ctx.fs)[None, :]
        # the SNR holds at the source (gain 1), judged against the power of the channel nearest to it
        ref = int(np.argmax(g))
        y += g[ref] * _scale_to_snr(n, ps, p, ctx.sos, ref=ref)
    elif family == "badchan":
        ch = _pick(C, max(1, int(round(p * C))), rng)
        sigma = rng.uniform(20.0, 50.0, size=(len(ch), 1))
        eta = rng.uniform(0.5, 1.0, size=(len(ch), 1))
        y[ch] = (1 - eta) * y[ch] + eta * sigma * rng.standard_normal((len(ch), T))
    elif family == "dropout":
        y[_pick(C, max(1, int(round(p * C))), rng)] = 0.0
    elif family == "gain":
        y *= np.exp(rng.uniform(-np.log(p), np.log(p), size=C))[:, None]
    elif family == "pops":
        for c in _pick(C, max(1, int(round(0.05 * C))), rng):
            for _ in range(int(rng.integers(1, 4))):
                t0, tau = rng.uniform(0.0, 3.0), rng.uniform(0.1, 0.5)
                sign = rng.choice([-1.0, 1.0])
                y[c] += sign * p * rms[c] * (t >= t0) * np.exp(-np.clip(t - t0, 0.0, None) / tau)
    else:
        raise ValueError(f"unknown corruption family {family!r}")
    return y.astype(np.float32)


def condition_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1
