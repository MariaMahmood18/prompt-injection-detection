import numpy as np
from sklearn.metrics import roc_curve

from src.evaluation.metrics import (
    bootstrap_ci, compute_metrics, notinject_report, paired_bootstrap, select_threshold,
    threshold_for_fpr, tpr_at_fpr, wilson_interval,
)


def _data(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    s = np.clip(rng.normal(0.35 + 0.3 * y, 0.2), 0, 1)
    return y, s


def test_tpr_at_fpr_matches_sklearn_roc():
    y, s = _data()
    fpr, tpr, _ = roc_curve(y, s)
    for t in (0.001, 0.01, 0.05, 0.2):
        ref = tpr[fpr <= t].max()
        assert abs(tpr_at_fpr(y, s, t) - ref) < 1e-9


def test_threshold_for_fpr_respects_target():
    y, s = _data(1)
    thr = threshold_for_fpr(y, s, 0.01)
    fpr = (s[y == 0] >= thr).mean()
    assert fpr <= 0.01 + 1e-12


def test_select_threshold_uses_given_data_only_and_is_sensible():
    y, s = _data(2)
    thr = select_threshold(y, s, "max_f1")
    assert 0.0 < thr < 1.0
    assert abs(select_threshold(y, s, "fpr", 0.05) - threshold_for_fpr(y, s, 0.05)) < 1e-12


def test_compute_metrics_flags_unresolvable_low_fpr():
    y, s = _data(3, n=1000)  # ~600 negatives: 0.1% FPR is not resolvable
    m = compute_metrics(y, (s >= 0.5).astype(int), s, [0.001, 0.01])
    assert m["tpr_at_0.001_fpr_resolvable"] == 0.0
    assert m["tpr_at_0.01_fpr_resolvable"] == 0.0  # 600*0.01 = 6 < 10


def test_bootstrap_ci_brackets_point_estimate():
    y, s = _data(4)
    pred = (s >= 0.5).astype(int)
    ci = bootstrap_ci(y, s, pred, targets=(0.01,), n_boot=200, seed=1)
    pt = compute_metrics(y, pred, s, [0.01])
    for k, key in (("roc_auc", "roc_auc"), ("f1", "f1"), ("tpr_at_0.01_fpr", "tpr_at_0.01_fpr")):
        assert ci[k][0] <= pt[key] <= ci[k][1]


def test_paired_bootstrap_detects_a_better_scorer():
    y, s = _data(5)
    better = np.clip(s + 0.25 * (2 * y - 1) * 0.5, 0, 1)
    out = paired_bootstrap(y, better, s, (better >= .5).astype(int), (s >= .5).astype(int), (0.01,), 200, 0)
    assert out["roc_auc"]["delta_mean"] > 0 and out["roc_auc"]["p_two_sided"] < 0.05


def test_wilson_and_notinject_report():
    lo, hi = wilson_interval(10, 100)
    assert lo < 0.10 < hi
    rep = notinject_report(np.array([0.9, 0.1, 0.2, 0.8]), {"t": 0.5}, groups=[1, 1, 2, 2])
    assert rep["t"]["fpr"] == 0.5 and rep["t"]["by_group"]["1"]["accuracy"] == 0.5
