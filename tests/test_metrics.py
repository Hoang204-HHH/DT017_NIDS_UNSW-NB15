"""Unit test: chỉ số tự cài đặt khớp scikit-learn; hiệu chuẩn và kiểm định hoạt động đúng trên ca biết trước."""
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

from nids.calibration import (IsotonicOvR, TemperatureScaler, brier_multiclass, ece_top_label, nll)
from nids.metrics import (accuracy, alert_metrics, bootstrap_metric_matrix, choose_threshold_youden, confusion,
                          macro_f1, mcnemar_exact, paired_bootstrap_pvalue, per_class_recall, percentile_ci,
                          roc_auc_ovr)


def _random_problem(n=4000, k=10, seed=0, sharp=3.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    logits = rng.normal(size=(n, k))
    logits[np.arange(n), y] += sharp * rng.random(n)
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return y, P


def test_confusion_based_metrics_match_sklearn():
    y, P = _random_problem()
    pred = P.argmax(1)
    cm = confusion(y, pred, 10)
    assert macro_f1(cm) == pytest.approx(f1_score(y, pred, average="macro"))
    assert accuracy(cm) == pytest.approx(accuracy_score(y, pred))
    assert np.allclose(per_class_recall(cm), recall_score(y, pred, average=None))


def test_ovr_auc_matches_sklearn_including_ties():
    y, P = _random_problem(seed=1)
    P = np.round(P, 2)                                         # tạo nhiều điểm hòa
    P = P / P.sum(1, keepdims=True)
    macro, per_class = roc_auc_ovr(y, P)
    assert macro == pytest.approx(roc_auc_score(y, P, multi_class="ovr", average="macro"))
    assert per_class[3] == pytest.approx(roc_auc_score(y == 3, P[:, 3]))


def test_macro_f1_counts_an_absent_prediction_as_zero():
    y = np.array([0, 0, 0, 1])
    cm = confusion(y, np.zeros(4, dtype=int), 2)               # không bao giờ đoán lớp hiếm
    assert accuracy(cm) == 0.75 and macro_f1(cm) == pytest.approx((6 / 7 + 0.0) / 2)


def test_ece_is_zero_when_confidence_equals_accuracy():
    rng = np.random.default_rng(0)
    n = 20000
    P = np.tile([0.8, 0.2], (n, 1))
    y = (rng.random(n) > 0.8).astype(int)                      # lớp 0 đúng ~80%
    assert ece_top_label(P, y) < 0.01
    assert ece_top_label(np.tile([0.99, 0.01], (n, 1)), y) == pytest.approx(0.19, abs=0.01)


def test_brier_and_nll_on_known_values():
    P = np.array([[1.0, 0.0], [0.5, 0.5]])
    y = np.array([0, 1])
    assert brier_multiclass(P, y) == pytest.approx(0.25)
    assert nll(P, y) == pytest.approx(-np.log(0.5) / 2)


def test_temperature_scaling_fixes_overconfidence_without_changing_predictions():
    y, P = _random_problem(n=8000, seed=2, sharp=2.0)
    over = P ** 4
    over /= over.sum(1, keepdims=True)                          # làm mô hình quá tự tin
    half = len(y) // 2
    ts = TemperatureScaler().fit(over[:half], y[:half])
    cal = ts.transform(over[half:])
    assert ts.temperature_ > 2.0
    assert nll(cal, y[half:]) < nll(over[half:], y[half:])
    assert ece_top_label(cal, y[half:]) < ece_top_label(over[half:], y[half:])
    assert np.array_equal(cal.argmax(1), over[half:].argmax(1))
    assert np.allclose(cal.sum(1), 1.0)


def test_isotonic_outputs_valid_distributions():
    y, P = _random_problem(n=3000, seed=3)
    Q = IsotonicOvR().fit(P[:1500], y[:1500]).transform(P[1500:])
    assert np.all(Q >= 0) and np.allclose(Q.sum(1), 1.0)


def test_youden_threshold_separates_and_alert_counts_add_up():
    y = np.array([0] * 50 + [3] * 50)                           # 0 = Normal, 3 = một họ tấn công
    P = np.zeros((100, 10))
    P[:50, 0], P[:50, 3] = 0.9, 0.1
    P[50:, 0], P[50:, 3] = 0.2, 0.8
    tau = choose_threshold_youden(y, P)
    m = alert_metrics(y, P, tau)
    assert 0.1 < tau <= 0.8
    assert m["detection_rate"] == 1.0 and m["false_alarm_rate"] == 0.0
    assert m["tp"] + m["fn"] + m["fp"] + m["tn"] == 100


def test_bootstrap_is_seeded_paired_and_stratified():
    y, P = _random_problem(n=3000, seed=4)
    good, bad = P.argmax(1), np.roll(P.argmax(1), 1)
    a = bootstrap_metric_matrix(y, {"good": good, "bad": bad}, 10, 200, seed=5)
    b = bootstrap_metric_matrix(y, {"good": good, "bad": bad}, 10, 200, seed=5)
    assert np.array_equal(a["good"], b["good"])                 # cùng seed => cùng kết quả
    delta = a["good"][:, 0] - a["bad"][:, 0]
    lo, hi = percentile_ci(delta)
    assert lo > 0 and paired_bootstrap_pvalue(delta) == pytest.approx(1 / 200)
    cm = confusion(y, good, 10)
    assert a["good"][:, 0].mean() == pytest.approx(macro_f1(cm), abs=0.02)


def test_bootstrap_pvalue_is_large_for_identical_systems():
    y, P = _random_problem(n=2000, seed=6)
    pred = P.argmax(1)
    m = bootstrap_metric_matrix(y, {"a": pred, "b": pred}, 10, 100, seed=1)
    assert paired_bootstrap_pvalue(m["a"][:, 0] - m["b"][:, 0]) == 1.0


def test_mcnemar_exact_known_case():
    y = np.zeros(20, dtype=int)
    a = np.zeros(20, dtype=int)                                 # A đúng cả 20
    b = np.array([1] * 8 + [0] * 12)                            # B sai 8
    r = mcnemar_exact(y, a, b)
    assert (r["a_only_correct"], r["b_only_correct"]) == (8, 0)
    assert r["p_value"] == pytest.approx(2 * 0.5 ** 8)
    assert mcnemar_exact(y, a, a)["p_value"] == 1.0


def test_average_precision_matches_sklearn_with_ties():
    """AUPRC tự cài đặt (nids.curves) khớp sklearn.average_precision_score, kể cả khi điểm số bị trùng."""
    from sklearn.metrics import average_precision_score

    from nids.curves import average_precision
    rng = np.random.default_rng(7)
    for _ in range(25):
        n = int(rng.integers(20, 3000))
        y = rng.random(n) < rng.uniform(0.01, 0.6)
        if not y.any():
            continue
        s = np.round(rng.random(n), int(rng.integers(1, 4)))      # làm tròn để tạo nhiều điểm hòa
        assert average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert np.isnan(average_precision(np.zeros(5, bool), rng.random(5)))


def test_net_benefit_reference_strategies():
    """NB của bộ phân loại hoàn hảo = tỷ lệ dương; cảnh báo mọi luồng = π − (1 − π)·p_t/(1 − p_t); NB của quy tắc τ cố định đúng công thức."""
    from nids.curves import net_benefit, net_benefit_fixed
    rng = np.random.default_rng(3)
    y = rng.random(5000) < 0.3
    pi = y.mean()
    pt = np.array([0.1, 0.3, 0.5, 0.8])
    assert net_benefit(y, y.astype(float), pt) == pytest.approx(np.full(len(pt), pi))
    assert net_benefit(y, np.ones(len(y)), pt) == pytest.approx(pi - (1 - pi) * pt / (1 - pt))
    p = rng.random(len(y))
    tp, fp = np.mean((p >= 0.4) & y), np.mean((p >= 0.4) & ~y)
    assert net_benefit_fixed(y, p, 0.4, pt) == pytest.approx(tp - fp * pt / (1 - pt))
    assert net_benefit(y, p, np.array([0.4])) == pytest.approx(net_benefit_fixed(y, p, 0.4, np.array([0.4])))
