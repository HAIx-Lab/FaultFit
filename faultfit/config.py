"""Fixed settings of the paper. Values were frozen before the final evaluation."""
SEED = 20261015

# recordings and preprocessing
EPOCH_TMIN, EPOCH_TMAX = -1.0, 4.0           # raw epoch around the cue (s)
CROP = (0.0, 3.0)                            # decoder window after the cue (s)
FS_MODEL = 128                               # decoder sampling rate (Hz)
BAND, FILTER_ORDER = (4.0, 38.0), 4          # Butterworth band-pass, applied forward and backward
N_FOLDS = {"physionet": 10, "cho2017": 10, "lee2019": 10, "bnci2014_001": 9}
VAL_FRACTION = 0.1                           # validation users (share of each fold's training users)

# virtual artefact sources and field spread
EOG_SOURCES = ("Fp1", "Fp2")
EMG_SOURCES = ("T7", "T8", "FT7", "FT8", "TP7", "TP8", "Fp1", "Fp2", "AF7", "AF8")
HEAD_RADIUS_M, GAIN_LENGTH_M = 0.0875, 0.05

# generic corruptions, used only for the early-stopping validation score
VAL_FAMILIES = ("white", "eog", "badchan", "dropout", "gain", "pops")
SEVERITY = {
    "white": (10.0, 5.0, 0.0, -3.0, -5.0),       # SNR (dB)
    "eog": (2.0, 0.0, -2.0, -5.0, -7.0),         # SNR (dB)
    "badchan": (0.1, 0.2, 0.3, 0.5, 0.7),        # share of channels
    "dropout": (0.1, 0.2, 0.3, 0.5, 0.7),        # share of channels
    "gain": (1.25, 1.5, 2.0, 4.0, 8.0),          # maximum gain factor
    "pops": (2.0, 4.0, 8.0, 16.0, 32.0),         # step size relative to the channel RMS
}
REAL_FAMILIES = ("real_blink", "real_eye_ud", "real_eye_lr", "real_head", "real_jaw")   # recorded in Cho2017

# the session fault model (paper Table I; every transformation: Supplementary Table S1)
FAULTS = {"cap_deg": (0.0, 8.0), "p_bridge": 0.15, "n_bridges": (1, 2), "p_loss": 0.15, "p_bursts": 0.5,
          "loss_onset": (0.2, 0.8), "loss_noisy_snr_db": -10.0, "contact_snr_db": (-6.0, 3.0),
          "hum_ratio": (0.5, 3.0), "hum_ratio_other": (0.0, 0.5), "drift_ratio": (1.0, 5.0),
          "drift_band": (0.1, 0.3), "bridge_noise_db": 20.0, "pops_mult": (1.0, 10.0),
          "burst": {"p_enter": 0.05, "p_exit": 0.3, "gain": 3.0}, "mains_hz": 60.0}
LEVELS = {"typical": (0.4, 0.6), "bad": (0.85, 0.95), "extreme": (0.95, 1.0)}   # severity percentiles
P_CLEAN = 0.5                                # FaultFit: probability that a training trial is shown clean

# alignment and test-time adaptation
EPS_SHRINK = 0.5                             # shrinkage of every alignment reference towards the identity
BUFFER, BN_MOMENTUM = 8, 0.1                 # trials in the adaptation buffer; batch-norm momentum
LR_ENT_GRID = (1e-5, 5e-5, 2e-4)             # OTTA, SAR, SoTTA: chosen per fold on clean validation streams
SAR = {"e0_frac": 0.4, "sam_rho": 0.05, "reset_ema": 0.2}
SOTTA = {"per_class": 4, "rho": 0.05, "conf_grid": (0.8, 0.9), "bn_momentum": 0.2, "temperature": 1.0}
DUALSTAGE = {"omega": 500.0, "alpha": 0.7, "lam_grid": (0.5, 1.0, 1.3), "lr_grid": (1e-5, 1e-4, 1e-3)}
ROTTA = {"capacity": 16, "update_every": 16, "alpha": 0.05, "nu": 0.001, "lambda_t": 1.0, "lambda_u": 1.0,
         "lr_grid": (1e-4, 1e-3), "noise": 0.1, "scale": 0.1, "shift": 8}

# training
TRAIN = {"batch_size": 64, "max_epochs": 150, "patience": 20}
PUBLISHED = {"lr": 1e-3, "wd": 0.0, "batch_size": 32, "max_epochs": 100}     # the pipeline published with T-TIME
OPTIM = {"eegnet": {"wd": 1e-3, "betas": (0.9, 0.999)},                      # EEGNet's lr: settings/learning_rates.json
         "shallow": {"lr": 6.25e-4, "wd": 0.0, "betas": (0.9, 0.999)},
         "conformer": {"lr": 2e-4, "wd": 0.0, "betas": (0.5, 0.999)}}
GENERIC_STRENGTH = {"gauss": 0.05, "chdrop": 0.4, "randcorr": 1.0}           # chosen on PhysioNet
SEEDS = (1, 2, 3)
