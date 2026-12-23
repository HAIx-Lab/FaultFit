# FaultFit

Code, frozen settings and results for

> S. S. Turankar and Y. K. Meena, *FaultFit: Fault-Aware Training for Gradient-Free Zero-Calibration Motor-Imagery
> Brain–Computer Interfaces*, submitted to IEEE Transactions on Human-Machine Systems, 2026.

FaultFit trains a motor-imagery decoder on recordings shown either as they are or as if the headset had been badly
fitted: a shifted cap, poor electrode contact, drift, and eye, muscle and movement artefacts. How often these faults
occur is measured on real recordings without labels. For a new user the decoder stays fixed. Only online Euclidean
alignment (EA) adapts, with no labels, no calibration and no gradient step.

## Check the paper's numbers (seconds, no data or GPU)

```bash
pip install -r requirements.txt
python scripts/reproduce_tables.py     # main comparisons, gain per method, fewer training users
python -m pytest -q                    # method checks, and the numbers above against the paper
```

## Run the experiments

**1. Download** the original files (each dataset keeps its own licence; none is redistributed here).

| Name | Source | Expected files under `--root` | Role |
|---|---|---|---|
| `cho2017` | [GigaDB 100295](https://doi.org/10.5524/100295) | `s01.mat` … `s52.mat` | test, 50 users |
| `lee2019` | [GigaDB 100542](https://doi.org/10.5524/100542) | `session1/s1/sess01_subj01_EEG_MI.mat` … | test, 54 users |
| `bnci2014_001` | [BNCI Horizon 2020, 001-2014](https://bnci-horizon-2020.eu/database/data-sets) | `A01T.mat`, `A01E.mat` … | test, 9 users |
| `physionet` | [EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) | `S001/S001R04.edf` … | development, 103 users |

Also put `EOG_all_epochs.npy` and `EMG_all_epochs.npy` from
[EEGdenoiseNet](https://github.com/ncclabsustech/EEGdenoiseNet) into `work/eegdenoisenet/`.

**2. Prepare, train, evaluate, compare**

```bash
python scripts/prepare_data.py --dataset cho2017 --root /data/cho2017
python scripts/train.py    --dataset cho2017 --decoder eegnet --training standard randcorr faultfit
python scripts/evaluate.py --dataset cho2017 --decoder eegnet \
       --runs ea_online@faultfit sar@standard ea_online@randcorr
python scripts/compare.py
```

These commands cover all folds and three seeds and need a GPU. For a quick check on a few files, add
`--subjects 1 2 3 4 5 6` to `prepare_data.py`, and `--n-folds 3 --folds 0 --seeds 1` to `train.py` and `evaluate.py`
(with `--epochs 2` for `train.py`).

| Option | Values |
|---|---|
| `--decoder` | `eegnet`, `shallow` (ShallowConvNet), `conformer` (EEG Conformer) |
| `--training` | `standard`; `faultfit`; generic augmentation `gauss`, `chdrop`, `randcorr`; `published`, `published_faultfit` (T-TIME's published pipeline); ablations `faultfit_no_contact`, `faultfit_x2`, `faultfit_clean25`, … |
| test-time method | `ea_online` (FaultFit's deployment), `none`, `ea_offline`, `otta`, `sar`, `sotta`, `ttime`, `dualstage`, `rotta` |
| `--conditions` | `clean`, `simulated`, `typical`, `bad`, `extreme`, `held_out`, `user_order`, `real_artefacts` |

`none` needs decoders trained with `--unaligned`. EEGNet on `physionet` needs `--lr`. Fewer training users: `--user-fraction 0.25`.

## Where things are

| Path | Content |
|---|---|
| `faultfit/fault_model.py`, `corruptions.py` | the session fault model |
| `faultfit/noise.py` | label-free measurement of bad channels and artefact rates |
| `faultfit/train.py`, `augment.py` | training pipelines |
| `faultfit/align.py`, `faultfit/tta/` | online EA and the compared test-time methods |
| `faultfit/folds.py`, `evaluate.py`, `orders.py`, `stats.py` | subject-wise folds, test conditions, statistics |
| `settings/` | learning rate of EEGNet per fold; measured fault rates of every test-set session |
| `results/` | accuracies and summary statistics behind the paper's tables |

All other settings are in `faultfit/config.py`.

## What the results folder contains

- `per_user_accuracy.csv`: accuracy per user, run and condition, averaged over sessions and noise seeds.
  - `main`: three-seed ensembles for EEGNet and one seed for the other decoders. EEGNet ablations use one seed.
  - `three_seeds`: three-seed ensembles for ShallowConvNet and EEG Conformer. With EEGNet from `main`, these give the
    paper's main comparisons.
  - `rotta`: RoTTA and online EA on the same decoders as `main`, with one noise seed.
  - `published_pipeline`: T-TIME's published training pipeline, and the shared pipeline next to it (one seed).
  - `fewer_users`: 25%, 50% and 100% of the training users (one seed).
- `offline_ea_gain_later_run.json`: four offline-EA cells that were computed in a later run.

## Scope and known limits

- This is a cleaned release of the research code. The cluster scheduling code was replaced by the scripts above. The
  functions for loading, fault simulation, training and adaptation were checked against the original code on CPU and
  give the same outputs (T-TIME up to floating-point rounding).
  Retraining on another GPU or library version will not reproduce accuracies to the last digit.
- EEGNet's learning rate per fold was chosen on validation users from {3e-4, 1e-3, 3e-3}, before the final run, with an
  earlier noise augmentation; that search is not included. The unaligned decoders behind `none` had their own search;
  `settings/learning_rates.json` holds both sets of values.
- Not included: the latent-space, cue-window, noise-realism and timing analyses.

## Third-party code

SAR, SoTTA, T-TIME and RoTTA are ports of their authors' code. Each file lists its source and every deviation; the
licences are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Dual-stage alignment was reimplemented from its paper.
