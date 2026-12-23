import numpy as np
import pytest
import torch

from faultfit.align import OnlineAligner, inv_sqrt, reference
from faultfit.evaluate import CONDITIONS, choose_settings, evaluate, session_input, session_profile
from faultfit.fault_model import HELD_OUT, TRAIN_COMPONENTS, sample_profile
from faultfit.folds import FIT, TEST, VAL, make_folds
from faultfit.models import ARCHS, build_model
from faultfit.orders import order_stream
from faultfit.train import TrainingTrials, load_decoder, make_config, train_decoder
from faultfit.tta import GRIDS, METHODS, run_method

CPU = torch.device("cpu")


def test_folds_partition_users_and_never_mix_roles():
    folds = make_folds(range(1, 51), 10)
    assert sorted(u for f in folds for u in f["test"]) == list(range(1, 51))
    for f in folds:
        assert not (set(f["test"]) & set(f["fit"]) or set(f["test"]) & set(f["val"]) or set(f["val"]) & set(f["fit"]))


def test_test_users_leave_no_trace_in_the_fold(fold):
    test_users = {int(u) for u in fold.keys[fold.role == TEST, 0]}
    assert not test_users & {int(r["subject"]) for r in fold.fit_rows}
    assert np.array_equal(fold.W[fold.role == TEST], np.tile(np.eye(16), ((fold.role == TEST).sum(), 1, 1)))
    assert not test_users & {int(s) for s in fold.subject[fold.trials(FIT, VAL)]}


def test_training_sessions_never_contain_held_out_faults(fold):
    for seed in range(200):
        p = sample_profile(fold.fit_rows, np.random.default_rng(seed), fold.train_ctx.pos, components=TRAIN_COMPONENTS)
        assert not p.bridges and p.loss is None and not p.bursts and not p.components & HELD_OUT


def test_held_out_condition_forces_all_three_unseen_faults(fold):
    k = next(iter(fold.streams(TEST)))
    p = session_profile(fold, k, "held_out", 0)
    assert p.bridges and p.loss is not None and p.bursts


def test_training_and_evaluation_use_different_artefact_segments(fold):
    for pool in ("eog_pool", "emg_pool"):
        a = {x.tobytes() for x in getattr(fold.train_ctx, pool)}
        assert not a & {x.tobytes() for x in getattr(fold.eval_ctx, pool)}


def test_faultfit_changes_about_half_of_the_trials_and_only_those(fold):
    std = TrainingTrials(fold, fold.trials(FIT), make_config("eegnet", "standard", 1, 1e-3))
    ff = TrainingTrials(fold, fold.trials(FIT), make_config("eegnet", "faultfit", 1, 1e-3))
    changed = [not torch.equal(std[0, i][0], ff[0, i][0]) for i in range(len(std))]
    assert 0.35 < np.mean(changed) < 0.65
    assert torch.equal(ff[3, 5][0], ff[3, 5][0])                 # seeded by (seed, epoch, trial)


def test_online_alignment_is_causal_and_ends_at_the_offline_reference():
    X = np.random.default_rng(0).standard_normal((12, 8, 384)).astype(np.float32)
    a, b = OnlineAligner(), OnlineAligner()
    out = [a.transform(x) for x in X]
    assert all(np.array_equal(b.transform(x), o) for x, o in zip(X[:5], out))
    assert np.allclose(out[-1], inv_sqrt(reference(X)) @ X[-1], atol=1e-5)


def test_user_driven_order_keeps_every_trial_and_repeats_classes():
    y = np.tile([0, 1], 50)
    idx = order_stream(np.arange(100), y, 0.9, 0)
    assert sorted(idx) == list(range(100)) and all(np.all(np.diff(idx[y[idx] == c]) > 0) for c in (0, 1))
    assert np.mean(y[idx][1:] == y[idx][:-1]) > 0.8


@pytest.mark.parametrize("arch", ARCHS)
def test_every_method_predicts_before_adapting_and_leaves_the_decoder_unchanged(arch):
    torch.manual_seed(0)
    model, X = build_model(arch, 8, 2, 384).eval(), torch.randn(18, 8, 384)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for m in METHODS:
        hp = dict(GRIDS.get(m, [{}])[-1])
        if m == "dualstage":
            hp.update(R_train=np.eye(8), n_train=100, a_val=0.7)
        p = run_method(m, [model], X, hp)
        assert p.shape == (18, 2) and np.isfinite(p).all() and np.allclose(p.sum(1), 1)
        if m != "ea_offline":                                    # causal: later trials cannot change earlier outputs
            assert np.allclose(run_method(m, [model], X[:12], hp), p[:12], atol=1e-6), m
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_train_and_evaluate_end_to_end(fold, tmp_path):
    for training in ("standard", "faultfit"):
        cfg = make_config("eegnet", training, 1, 3e-3, max_epochs=3, num_workers=0, batch_size=16)
        train_decoder(cfg, fold, tmp_path / training, CPU)
    model = load_decoder(tmp_path / "faultfit", fold, CPU)
    rows = evaluate([model], fold, "ea_online", CPU)
    assert {r["condition"] for r in rows} == set(CONDITIONS)
    assert all(0 <= r["accuracy"] <= 1 and r["n_trials"] == 16 for r in rows)
    assert choose_settings("sar", [model], fold, CPU) in GRIDS["sar"]


def test_clean_condition_is_the_recording_itself(fold):
    k, trials = next(iter(fold.streams(TEST).items()))
    X, idx = session_input(fold, k, trials, "clean", 0)
    assert np.array_equal(idx, trials) and np.array_equal(X[0].numpy(), fold.prep(fold.X[trials[0]]))


def test_every_fold_has_a_published_learning_rate_with_and_without_alignment():
    from _common import learning_rate

    from faultfit.config import N_FOLDS
    for dataset in ("cho2017", "lee2019", "bnci2014_001"):
        for aligned in (True, False):
            rates = [learning_rate(dataset, "eegnet", f, aligned) for f in range(N_FOLDS[dataset])]
            assert set(rates) <= {3e-4, 1e-3, 3e-3}
    assert learning_rate("cho2017", "eegnet", 1, False) != learning_rate("cho2017", "eegnet", 1)
