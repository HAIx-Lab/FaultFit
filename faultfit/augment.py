"""Generic augmentation baselines (cf. Rommel et al. 2022).

  gauss     additive white noise, std = strength x each trial's per-channel std
  chdrop    each channel zeroed with probability strength (at least one channel per augmented trial)
  randcorr  per trial one of: gauss (0.2 m), chdrop (0.4 m), smooth time mask (0.5 m of the window), FT surrogate
            (phase noise up to m x pi, the same for every channel), m = strength

Each trial of a batch is augmented with probability p; a seeded generator makes it deterministic. Implemented in torch
(the same operations as braindecode's GaussianNoise, ChannelsDropout, SmoothTimeMask and FTSurrogate) so one generator
drives every draw. The input tensor is never modified.
"""
from __future__ import annotations

import math

import torch

GENERIC = ("gauss", "chdrop", "randcorr")


def _rand(shape, g, device):
    return torch.rand(shape, generator=g).to(device)


def _gauss(x, s, g):
    sd = x.std(dim=-1, keepdim=True)
    return x + torch.randn(x.shape, generator=g).to(x.device, x.dtype) * sd * s


def _chdrop(x, p, g):
    n, C, _ = x.shape
    keep = _rand((n, C), g, x.device) >= p
    none = keep.all(dim=1)
    if none.any():                                            # an augmented trial always changes
        pick = torch.randint(0, C, (int(none.sum()),), generator=g).to(x.device)
        keep[none.nonzero(as_tuple=True)[0], pick] = False
    return x * keep[:, :, None].to(x.dtype)


def _time_mask(x, frac, g):
    n, _, T = x.shape
    L = max(1, int(round(frac * T)))
    start = torch.randint(0, max(1, T - L + 1), (n,), generator=g).to(x.device)
    t = torch.arange(T, device=x.device)[None, :]
    k = 4.0 / max(1.0, L / 20)                                  # smooth (sigmoid) edges
    m = torch.sigmoid(k * (t - start[:, None])) * torch.sigmoid(k * (start[:, None] + L - t))
    return x * (1 - m)[:, None, :].to(x.dtype)


def _ft_surrogate(x, mag, g):
    n, _, T = x.shape
    f = torch.fft.rfft(x.double(), dim=-1)
    phase = _rand((n, 1, f.shape[-1]), g, x.device).double() * 2 * math.pi * mag / 2   # up to mag * pi
    return torch.fft.irfft(f * torch.exp(1j * phase), n=T, dim=-1).to(x.dtype)


def _randcorr(x, m, g):
    out = x.clone()
    which = torch.randint(0, 4, (len(x),), generator=g)
    for k, fn in enumerate((lambda v: _gauss(v, 0.2 * m, g), lambda v: _chdrop(v, 0.4 * m, g),
                            lambda v: _time_mask(v, 0.5 * m, g), lambda v: _ft_surrogate(v, m, g))):
        idx = (which == k).nonzero(as_tuple=True)[0]
        if len(idx):
            out[idx.to(x.device)] = fn(x[idx.to(x.device)])
    return out


_OPS = {"gauss": _gauss, "chdrop": _chdrop, "randcorr": _randcorr}


def augment_batch(x: torch.Tensor, name: str, strength: float, p: float = 0.5, generator=None) -> torch.Tensor:
    """x [n, C, T] -> a new tensor with each trial augmented with probability p."""
    if name not in _OPS:
        raise ValueError(f"unknown augmentation {name!r}; known {GENERIC}")
    if p <= 0:
        return x
    g = generator if generator is not None else torch.Generator().manual_seed(int(torch.randint(0, 2**31, (1,))))
    sel = (_rand((len(x),), g, x.device) < p).nonzero(as_tuple=True)[0]
    out = x.clone()
    if len(sel):
        out[sel] = _OPS[name](x[sel], float(strength), g)
    return out
