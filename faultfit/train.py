"""Training: the shared pipeline (standard), generic augmentation, FaultFit, and the pipeline published with T-TIME.

FaultFit changes only what a training trial looks like. With probability P_CLEAN the trial is shown as recorded, and
otherwise inside a simulated faulty session drawn for its user and epoch (training components and training artefact
segments only). The loss is cross-entropy.
"""
from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler

from .augment import GENERIC, augment_batch
from .config import GENERIC_STRENGTH, OPTIM, P_CLEAN, PUBLISHED, TRAIN, VAL_FAMILIES
from .corruptions import condition_seed, corrupt
from .fault_model import TRAIN_COMPONENTS, apply_trial, profile_seed, sample_profile
from .folds import FIT, VAL, Fold
from .models import build_model

ABLATIONS = {**{f"faultfit_no_{c}": {"components": TRAIN_COMPONENTS - {c}} for c in sorted(TRAIN_COMPONENTS)},
             "faultfit_x0.5": {"gain": 0.5}, "faultfit_x2": {"gain": 2.0},
             **{f"faultfit_clean{int(100 * p)}": {"p_clean": p} for p in (0.0, 0.25, 0.75)}}
TRAININGS = ("standard", *GENERIC, "faultfit", *ABLATIONS, "published", "published_faultfit")


@dataclass
class TrainConfig:
    arch: str = "eegnet"
    training: str = "faultfit"
    lr: float = 1e-3
    wd: float = 1e-3
    betas: tuple = (0.9, 0.999)
    seed: int = 1
    batch_size: int = TRAIN["batch_size"]
    max_epochs: int = TRAIN["max_epochs"]
    patience: int = TRAIN["patience"]
    num_workers: int = 4
    aligned: bool = True          # offline EA per session; False only for the "no adaptation" decoders
    published: bool = False       # Adam, constant lr, no early stopping: the last epoch's model


def make_config(arch: str, training: str, seed: int, lr: float | None = None, aligned: bool = True,
                **overrides) -> TrainConfig:
    if training not in TRAININGS:
        raise ValueError(f"unknown training {training!r}; known: {TRAININGS}")
    opt = dict(OPTIM[arch])
    if lr is None and "lr" not in opt and not training.startswith("published"):
        raise ValueError("EEGNet's learning rate is chosen per fold (settings/learning_rates.json); pass lr")
    cfg = TrainConfig(arch=arch, training=training, seed=int(seed), aligned=aligned,
                      lr=float(lr if lr is not None else opt.get("lr", PUBLISHED["lr"])), wd=opt["wd"],
                      betas=opt["betas"])
    if training.startswith("published"):
        cfg = replace(cfg, **PUBLISHED, published=True)
    return replace(cfg, **overrides)


class TrainingTrials(Dataset):
    """One item per training trial and epoch; keys are (epoch, i), so worker processes need no epoch state."""

    def __init__(self, fold: Fold, trials, cfg: TrainConfig, rows=None):
        self.fold, self.trials, self.cfg = fold, np.asarray(trials, dtype=np.int64), cfg
        self.faulty = "faultfit" in cfg.training
        extra = ABLATIONS.get(cfg.training, {})
        self.components = extra.get("components", TRAIN_COMPONENTS)
        self.gain, self.p_clean = extra.get("gain", 1.0), extra.get("p_clean", P_CLEAN)
        self.rows = fold.fit_rows if rows is None else rows

    def __len__(self):
        return len(self.trials)

    def __getitem__(self, key):
        (epoch, i), fold = key, self.fold
        t = int(self.trials[i])
        s = int(fold.subject[t])
        x = fold.X[t]
        if self.faulty:
            rng = np.random.default_rng([self.cfg.seed, epoch, t])
            if rng.random() >= self.p_clean:
                profile = sample_profile(self.rows, np.random.default_rng(
                    profile_seed(s, epoch, f"train{self.cfg.seed}", 0)), fold.train_ctx.pos, components=self.components)
                x = apply_trial(x, replace(profile, gain=self.gain), rng, fold.train_ctx, fold.ps[s], rng.random(), s)
        x = fold.prep(x)
        if self.cfg.aligned:
            x = np.ascontiguousarray(fold.W[fold.stream[t]] @ x, dtype=np.float32)
        return torch.from_numpy(x), int(fold.y[t])


class EpochSampler(Sampler):
    """Shuffled (epoch, i) keys, so one DataLoader with persistent workers serves the whole run."""

    def __init__(self, n: int, generator: torch.Generator):
        self.n, self.generator, self.epoch = int(n), generator, 0

    def __len__(self):
        return self.n

    def __iter__(self):
        torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        for i in RandomSampler(range(self.n), generator=self.generator):
            yield (self.epoch, i)


def validation_sets(fold: Fold, aligned: bool = True) -> dict:
    """Early stopping: the validation users' trials, clean and under six generic corruptions (fixed, seeded). They use
    training artefact segments and none of the fault model."""
    trials, out = fold.trials(VAL), {}
    for fam in ("clean", *VAL_FAMILIES):
        X = np.empty((len(trials), len(fold.ch_names), fold.pre.n), dtype=np.float32)
        for j, t in enumerate(trials):
            t, s = int(t), int(fold.subject[t])
            family = None if fam == "clean" else fam
            level = 0 if family is None else 1 + condition_seed("val", "level", t, family) % 5
            rng = np.random.default_rng(condition_seed("val", s, t, family, level))
            x = fold.prep(corrupt(fold.X[t], family, level, rng, fold.train_ctx, fold.ps[s]))
            X[j] = fold.W[fold.stream[t]] @ x if aligned else x
        out[fam] = torch.from_numpy(X)
    return out


@torch.no_grad()
def _accuracy(model, X, y, device, bs: int = 512) -> float:
    model.eval()
    p = torch.cat([torch.softmax(model(X[i:i + bs].to(device)).float(), dim=-1).cpu() for i in range(0, len(X), bs)])
    return float((p.argmax(1) == y).float().mean())


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def train_decoder(cfg: TrainConfig, fold: Fold, out_dir, device, *, trials=None, rows=None, val_sets=None) -> dict:
    """Train one decoder; writes model.pt, log.csv and config.json into out_dir.
    trials, rows: a subset of the FIT users' trials and measured sessions (the "fewer training users" experiment)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_sets = validation_sets(fold, cfg.aligned) if val_sets is None else val_sets
    y_val = torch.as_tensor(fold.y[fold.trials(VAL)])
    _seed_everything(cfg.seed)
    model = build_model(cfg.arch, len(fold.ch_names), 2, fold.pre.n).to(device)
    data = TrainingTrials(fold, fold.trials(FIT) if trials is None else trials, cfg, rows)
    sampler = EpochSampler(len(data), torch.Generator().manual_seed(cfg.seed))
    loader = DataLoader(data, sampler=sampler, batch_size=cfg.batch_size, drop_last=True, num_workers=cfg.num_workers,
                        generator=torch.Generator().manual_seed(0), pin_memory=device.type == "cuda",
                        persistent_workers=cfg.num_workers > 0)
    if cfg.published:
        opt, sched = torch.optim.Adam(model.parameters(), lr=cfg.lr), None
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd, betas=tuple(cfg.betas))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    aug = cfg.training if cfg.training in GENERIC else None
    aug_rng = torch.Generator().manual_seed(int(cfg.seed) + 7919)
    best, best_epoch, best_state, bad, log = -1.0, -1, None, 0, []
    for epoch in range(cfg.max_epochs):
        model.train()
        sampler.epoch, losses = epoch, []
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device)
            if aug:
                x = augment_batch(x, aug, GENERIC_STRENGTH[aug], p=0.5, generator=aug_rng)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        if sched is not None:
            sched.step()
        acc = {k: _accuracy(model, v, y_val, device) for k, v in val_sets.items()}
        score = 0.5 * acc["clean"] + 0.5 * float(np.mean([acc[f] for f in VAL_FAMILIES]))
        log.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_score": score, "val_clean": acc["clean"]})
        if cfg.published or score > best:
            best, best_epoch, bad = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if not all(torch.isfinite(v).all() for v in best_state.values() if v.is_floating_point()):
        raise RuntimeError("the trained weights are not finite")
    torch.save(best_state, out_dir / "model.pt")
    with open(out_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    result = {**asdict(cfg), "best_epoch": best_epoch, "epochs_run": len(log), "val_score": best}
    (out_dir / "config.json").write_text(json.dumps(result, indent=1))
    return result


def load_decoder(run_dir, fold: Fold, device):
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    model = build_model(cfg["arch"], len(fold.ch_names), 2, fold.pre.n)
    model.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location="cpu"))
    return model.to(device).eval()
