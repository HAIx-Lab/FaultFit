"""The three decoders, built with braindecode for 128 Hz, 384-sample inputs.

Temporal sizes of ShallowFBCSPNet and EEGConformer are braindecode's 250 Hz defaults x 128/250.
"""
from __future__ import annotations

import inspect

import braindecode.models as bm

ARCHS = ("eegnet", "shallow", "conformer")


def build_model(name: str, n_chans: int, n_outputs: int, n_times: int):
    common = {"n_chans": n_chans, "n_outputs": n_outputs, "n_times": n_times}
    if name == "eegnet":
        cls = getattr(bm, "EEGNetv4", None) or getattr(bm, "EEGNet")
        return cls(**common, F1=8, D=2, F2=16, kernel_length=64, drop_prob=0.25)
    if name == "shallow":
        return bm.ShallowFBCSPNet(**common, n_filters_time=40, filter_time_length=13, pool_time_length=38,
                                  pool_time_stride=8, drop_prob=0.5, final_conv_length="auto")
    if name == "conformer":
        # braindecode 0.8 and >= 1.x name the depth and heads arguments differently
        params = inspect.signature(bm.EEGConformer).parameters
        depth_key = "num_layers" if "num_layers" in params else "att_depth"
        heads_key = "num_heads" if "num_heads" in params else "att_heads"
        return bm.EEGConformer(**common, n_filters_time=40, filter_time_length=13, pool_time_length=38,
                               pool_time_stride=8, drop_prob=0.5, att_drop_prob=0.5, final_fc_length="auto",
                               **{depth_key: 6, heads_key: 10})
    raise ValueError(f"unknown model {name!r}")


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
