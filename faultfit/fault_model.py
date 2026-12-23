"""The session fault model (paper Section II-B).

A profile is drawn once per user and session and applied to the real recording: the same session, recorded with a worse
headset fit. It combines measured rates (faultfit.noise) with setup faults: cap shift, poor-contact channels (pink noise,
power line interference, drift), and eye, muscle and jump events. Gel bridges, contact loss and motion bursts are held
out of training. Every noise term is scaled to the channel's own in-band power, never in absolute microvolts.
Order: cap shift, events, contact noise / interference / drift, bridges, contact loss.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .config import FAULTS, LEVELS
from .corruptions import _pink, _scale_to_snr, condition_seed, corrupt_at, recorded
from .noise import severity

TRAIN_COMPONENTS = frozenset({"cap", "contact", "hum", "drift", "events"})   # "hum": power line interference
HELD_OUT = frozenset({"bridge", "loss", "bursts"})
ALL_COMPONENTS = TRAIN_COMPONENTS | HELD_OUT
REAL_EYE = ("real_blink", "real_eye_ud", "real_eye_lr")
EVENTS = ("eye", "muscle", "jump")


@dataclass(frozen=True)
class SessionProfile:
    cap_deg: float = 0.0
    contact: tuple = ()           # ((channel, snr_db, hum_ratio, drift_ratio), ...)
    bridges: tuple = ()           # ((i, j), ...)
    loss: tuple | None = None     # (channel, onset_frac, "flat" | "noisy")
    hum_ratio: float = 0.0        # session-level hum on every channel, relative to its in-band RMS
    drift_growth: bool = False
    rates: dict = field(default_factory=lambda: {e: 0.0 for e in EVENTS})
    snr_db: dict = field(default_factory=lambda: {"eye": 0.0, "muscle": 0.0, "jump": 0.0})
    bursts: bool = False
    components: frozenset = frozenset()
    real: bool = False
    row: int = -1                 # the measured session the rates were drawn from
    gain: float = 1.0             # intensity ablation: scales everything the session adds


def profile_seed(subject, session, condition, seed) -> int:
    return condition_seed("session", subject, session, condition, seed)


def _finite_median(rows, key) -> float:
    v = np.array([float(r[key]) for r in rows if r.get(key) is not None and np.isfinite(float(r[key]))])
    return float(np.median(v)) if len(v) else 0.0


def _row_choices(rows, level) -> np.ndarray:
    if level is None:
        return np.arange(len(rows))
    sev = severity(rows)
    q = np.argsort(np.argsort(sev)) / max(len(rows) - 1, 1)
    lo, hi = LEVELS[level]
    idx = np.flatnonzero((q >= lo - 1e-9) & (q <= hi + 1e-9))
    return idx if len(idx) else np.array([int(np.argmin(np.abs(q - 0.5 * (lo + hi))))])


def _neighbour_pairs(pos, k, rng) -> tuple:
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    out, used = [], set()
    for i in rng.permutation(len(pos)):
        j = int(np.argmin(d[i]))
        if i in used or j in used:
            continue
        out.append((int(min(i, j)), int(max(i, j))))
        used |= {int(i), j}
        if len(out) == k:
            break
    return tuple(out)


def sample_profile(rows, rng, pos, *, components, level=None, real=False, force=frozenset()) -> SessionProfile:
    """Draw one session: the rates of a measured session (any, or one within a severity band) plus setup faults.
    `force` switches the held-out faults on with probability 1 (the held-out test condition)."""
    S, pos = FAULTS, np.asarray(pos, dtype=np.float64)
    comps = frozenset(components) | frozenset(force)
    C = len(pos)
    idx = _row_choices(rows, level)
    i = int(idx[int(rng.integers(len(idx)))])
    r = rows[i]
    val = lambda k: float(r[k]) if r.get(k) is not None and np.isfinite(float(r[k])) else _finite_median(rows, k)
    cap = float(rng.uniform(*S["cap_deg"]) * rng.choice([-1.0, 1.0])) if "cap" in comps else 0.0
    contact = ()
    if "contact" in comps:
        chans = rng.choice(C, min(C, int(round(val("bad_frac") * C))), replace=False)
        contact = tuple((int(c), float(rng.uniform(*S["contact_snr_db"])),
                         float(rng.uniform(*S["hum_ratio"])) if "hum" in comps else 0.0,
                         float(rng.uniform(*S["drift_ratio"])) if "drift" in comps else 0.0) for c in chans)
    p_bridge, p_loss, p_bursts = S["p_bridge"], S["p_loss"], S["p_bursts"]
    if level == "bad":
        p_bridge, p_loss = min(1.0, 2 * p_bridge), min(1.0, 2 * p_loss)
    elif level == "extreme":
        p_bridge, p_loss = 1.0, 1.0
    p_bridge = 1.0 if "bridge" in force else p_bridge
    p_loss = 1.0 if "loss" in force else p_loss
    p_bursts = 1.0 if "bursts" in force else p_bursts
    bridges = ()
    if "bridge" in comps and rng.random() < p_bridge:
        bridges = _neighbour_pairs(pos, int(rng.integers(S["n_bridges"][0], S["n_bridges"][1] + 1)), rng)
    loss = None
    if "loss" in comps and rng.random() < p_loss:
        loss = (int(rng.integers(C)), float(rng.uniform(*S["loss_onset"])), str(rng.choice(["flat", "noisy"])))
    events = "events" in comps
    return SessionProfile(
        cap_deg=cap, contact=contact, bridges=bridges, loss=loss,
        hum_ratio=float(rng.uniform(*S["hum_ratio_other"])) if "hum" in comps else 0.0,
        drift_growth="drift" in comps,
        rates={"eye": val("eye_rate") if events else 0.0, "muscle": val("muscle_rate") if events else 0.0,
               "jump": val("jump_rate") if events else 0.0},
        snr_db={"eye": val("eye_snr_db"), "muscle": val("muscle_snr_db"), "jump": val("jump_snr_db")},
        bursts=bool("bursts" in comps and rng.random() < p_bursts), components=comps, real=bool(real), row=i)


def recorded_snr_db(ctx, ps, subject, family) -> float:
    """The user's own recorded artefact strength: in-band SNR at its most affected channel (mean of both segments)."""
    seg = np.asarray(ctx.real_pools[int(subject)][family], dtype=np.float64)
    seg = seg - seg.mean(axis=-1, keepdims=True)
    pn = (sosfiltfilt(ctx.sos, seg, axis=-1) ** 2).mean(axis=(0, 2))
    ref = int(np.argmax(pn))
    return float(10.0 * np.log10(max(float(ps[ref]), 1e-20) / max(float(pn[ref]), 1e-20)))


def _event(y, fam, profile, rng, ctx, ps, subject):
    if profile.real:
        if ctx.real_pools is None or subject is None or int(subject) not in ctx.real_pools:
            raise ValueError(f"real session: no recorded artefacts for subject {subject}")
        name = {"eye": REAL_EYE[int(rng.integers(len(REAL_EYE)))], "muscle": "real_jaw", "jump": "real_head"}[fam]
        return recorded(y, name, recorded_snr_db(ctx, ps, subject, name), rng, ctx, ps, subject)
    if fam == "eye":
        return corrupt_at(y, "eog", profile.snr_db["eye"], rng, ctx, ps)
    if fam == "muscle":
        return corrupt_at(y, "emg", profile.snr_db["muscle"], rng, ctx, ps)
    mult = float(np.clip(10.0 ** (-profile.snr_db["jump"] / 20.0), *FAULTS["pops_mult"]))
    return corrupt_at(y, "pops", mult, rng, ctx, ps)


def _lowband(rng, T, fs) -> np.ndarray:
    lo, hi = FAULTS["drift_band"]
    sos = butter(2, (lo, hi), btype="bandpass", fs=fs, output="sos")
    pad = int(20 * fs)
    v = sosfiltfilt(sos, rng.standard_normal(T + 2 * pad))[pad:pad + T]
    return v / max(float(v.std()), 1e-12)


def _hum(rng, n_ch, T, fs) -> np.ndarray:
    t = np.arange(T) / fs
    ph = rng.uniform(0.0, 2 * np.pi, size=(n_ch, 1))
    return np.sqrt(2.0) * np.sin(2 * np.pi * FAULTS["mains_hz"] * t[None, :] + ph)   # unit power


def _cap(y, profile, ctx):
    return ctx.rotation_matrix(profile.cap_deg) @ y if profile.cap_deg else y


def _faults(y, profile, rng, ctx, ps, pos_frac):
    """Contact noise, hum and drift, session hum, bridges (after the events, before contact loss)."""
    C, T = y.shape
    for c, snr, hum, drift in profile.contact:
        y[c] += _scale_to_snr(_pink(rng, 1, T), ps[c:c + 1], snr, ctx.sos)[0]
        if hum:
            y[c] += hum * np.sqrt(ps[c]) * _hum(rng, 1, T, ctx.fs)[0]
        if drift and profile.drift_growth:
            y[c] += drift * np.sqrt(ps[c]) * float(pos_frac) * _lowband(rng, T, ctx.fs)
    if profile.hum_ratio:
        y += profile.hum_ratio * np.sqrt(ps)[:, None] * _hum(rng, C, T, ctx.fs)
    for i, j in profile.bridges:
        m = 0.5 * (y[i] + y[j])
        tiny = _scale_to_snr(rng.standard_normal((2, T)), ps[[i, j]], FAULTS["bridge_noise_db"], ctx.sos)
        y[i], y[j] = m + tiny[0], m + tiny[1]
    return y


def _one(x, profile, rng, ctx, ps, pos_frac, fire, loss_active, subject):
    ps = np.asarray(ps, dtype=np.float64)
    y = _cap(np.array(x, dtype=np.float64, copy=True), profile, ctx)
    base = y.copy() if profile.gain != 1.0 else None
    for fam in EVENTS:
        if fam in fire:
            y = np.asarray(_event(y, fam, profile, rng, ctx, ps, subject), dtype=np.float64)
    y = _faults(y, profile, rng, ctx, ps, pos_frac)
    if base is not None:
        y = base + profile.gain * (y - base)
    if loss_active:
        c, _, mode = profile.loss
        y[c] = 0.0 if mode == "flat" else _scale_to_snr(_pink(rng, 1, y.shape[1]), ps[c:c + 1],
                                                       FAULTS["loss_noisy_snr_db"], ctx.sos)[0]
    return y


def _schedule(n, profile, rng) -> list:
    """Which events fire at each position: Bernoulli at the session rates, raised in busy stretches when bursts."""
    b = FAULTS["burst"]
    busy, out = False, []
    for _ in range(n):
        if profile.bursts:
            busy = (rng.random() < b["p_enter"]) if not busy else not (rng.random() < b["p_exit"])
        mult = b["gain"] if busy else 1.0
        out.append({e for e in EVENTS if rng.random() < min(1.0, profile.rates[e] * mult)})
    return out


def apply_trial(x, profile, rng, ctx, ps, position_frac, subject=None) -> np.ndarray:
    """One training trial at a session position: independent events at the session rates, no bursts, no loss."""
    fire = {e for e in EVENTS if rng.random() < profile.rates[e]}
    return _one(x, profile, rng, ctx, ps, position_frac, fire, False, subject)


def apply_session(fold, trials, profile, *, seed) -> np.ndarray:
    """[n, C, T] raw epochs: a test session, its trials in this order, under the profile (evaluation artefacts)."""
    trials = np.asarray(trials, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    n = len(trials)
    fire = _schedule(n, profile, rng)
    onset = None if profile.loss is None else int(round(profile.loss[1] * n))
    out = np.empty((n,) + fold.X.shape[1:], dtype=np.float32)
    for j, t in enumerate(trials):
        s = int(fold.subject[t])
        out[j] = _one(fold.X[int(t)], profile, rng, fold.eval_ctx, fold.ps[s], j / max(n - 1, 1), fire[j],
                      onset is not None and j >= onset, s)
    return out
