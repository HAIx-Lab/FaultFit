"""The published accuracies reproduce the numbers printed in the paper."""
import pytest
from reproduce_tables import gain, load, rotta_rows, three_seeds

from faultfit.stats import compare

ACC = load()


def main(d, m, t, c):
    return ACC.get(("main", d, m, t, 100, c), {})


def test_table_iii_three_seeds():
    rows = compare(three_seeds(ACC))
    diffs = [round(100 * r["diff"], 2) for r in rows]
    assert diffs == [-0.02, -0.50, 2.36, 2.07, 0.22, 0.03, -0.61, 3.44, 0.48, 0.45, 1.04, 1.08, 4.88, 2.36, 0.98]
    holm = [round(r["holm_p"], 3) for r in rows]
    assert holm == [0.024, 1.0, 0.001, 0.001, 1.0, 0.004, 1.0, 0.001, 1.0, 1.0, 0.002, 0.008, 0.001, 0.001, 0.661]
    assert sum(r["supported"] for r in rows) == 9
    assert [round(100 * r["lo"], 2) for r in rows] == [-0.66, -1.67, 1.58, 1.26, -0.57, -0.50, -1.71, 2.78, -0.30, -0.49,
                                                       0.33, -0.07, 4.05, 1.60, -0.17]
    assert [r["n"] for r in rows] == [113, 50, 113, 113, 50] * 3


def test_rotta_table():
    ea, on_faultfit = rotta_rows(ACC)
    assert [round(100 * r["diff"], 2) for r in ea] == [0.02, 1.34, 1.47, 2.13, 0.67, -0.07, 0.31, 0.47, 1.25, 0.67,
                                                       0.51, 1.58, 1.51, 3.13, 0.43]
    assert [round(100 * r["diff"], 2) for r in on_faultfit] == [0.46, 0.64, 0.52, 0.57, 0.34, 0.24, 0.28, 0.39, 0.15,
                                                                0.11, 0.27, 0.27, 0.34, 0.32, 0.22]
    assert [round(r["holm_p"], 3) for r in ea] == [1.0, 0.002, 0.001, 0.001, 1.0, 1.0, 1.0, 1.0, 0.004, 1.0, 0.994,
                                                   0.001, 0.002, 0.001, 1.0]
    assert [round(r["holm_p"], 3) for r in on_faultfit] == [0.012, 0.001, 0.013, 0.001, 0.535, 0.058, 0.032, 0.001,
                                                            0.286, 0.566, 0.041, 0.081, 0.018, 0.016, 0.535]


def test_frozen_analysis_recomputed_from_users():
    rows = compare(main)
    assert [round(100 * r["diff"], 2) for r in rows] == [-0.02, -0.50, 2.36, 2.07, 0.22, -0.14, 0.16, 2.90, 0.84, 0.60,
                                                         1.13, 0.85, 5.03, 2.85, 0.95]
    assert [round(100 * r["lo"], 2) for r in rows] == [-0.66, -1.67, 1.58, 1.26, -0.57, -0.70, -1.01, 2.16, 0.01, -0.54,
                                                       0.41, -0.41, 4.20, 1.87, -0.25]
    assert [r["n"] for r in rows] == [113, 50, 113, 113, 50] * 3


@pytest.mark.parametrize("decoder, method, condition, expected", [
    ("eegnet", "ea_online", "clean", 0.29), ("eegnet", "ea_online", "typical", 1.90),
    ("eegnet", "ea_online", "extreme", 3.90), ("eegnet", "sar", "simulated", 1.08),
    ("shallow", "ea_online", "held_out", 1.57), ("conformer", "ea_online", "user_order", 2.54)])
def test_gain_per_method(decoder, method, condition, expected):
    g = gain(main(decoder, method, "faultfit", condition), main(decoder, method, "standard", condition))
    assert round(g, 2) == expected
