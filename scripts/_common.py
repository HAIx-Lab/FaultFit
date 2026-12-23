import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # run the scripts without installing the package


def pick_device(name: str):
    import torch
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


def learning_rate(dataset: str, decoder: str, fold: int, aligned: bool = True):
    """EEGNet's published learning rate for this fold; the other decoders have one fixed rate (faultfit.config)."""
    import json
    if decoder != "eegnet":
        return None
    table = json.loads((ROOT / "settings" / "learning_rates.json").read_text())["eegnet" if aligned else "eegnet_unaligned"]
    if dataset not in table:
        raise SystemExit(f"no published EEGNet learning rate for {dataset}; pass --lr")
    return table[dataset][fold]


def run_dir(work, dataset, decoder, training, aligned, fold, seed) -> Path:
    return Path(work) / "decoders" / dataset / decoder / (training + ("" if aligned else "_unaligned")) \
        / f"fold{fold}" / f"seed{seed}"
