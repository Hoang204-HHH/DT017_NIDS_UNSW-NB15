"""Negative test: các tình huống lỗi / "tấn công" được phép lên chính pipeline.

Mỗi test cố tình đưa vào một điều kiện xấu và kiểm tra hệ thống TỪ CHỐI rõ ràng hoặc xử lý an toàn.
"""
import numpy as np
import pandas as pd
import pytest

from nids.data import (FEATURES, TARGET, LeakageError, SchemaError, assert_no_forbidden, assert_no_leakage, get_xy,
                       validate_frame)
from nids.features import make_preprocessor, signed_log1p
from nids.models import build_pipeline, fit_pipeline
from conftest import make_synthetic


@pytest.mark.parametrize("leaky", ["label", "id", "attack_cat"])
def test_forbidden_column_in_features_is_rejected(leaky):
    with pytest.raises(LeakageError, match=leaky):
        assert_no_forbidden(FEATURES + [leaky])


def test_label_column_never_reaches_the_model(synthetic):
    X, _ = get_xy(validate_frame(synthetic))
    assert not {"label", "id", "attack_cat"} & set(X.columns)


def test_overlap_between_train_and_test_raises(synthetic):
    df = validate_frame(synthetic)
    with pytest.raises(LeakageError, match="train.*test"):
        assert_no_leakage(train=df.iloc[:300], test=df.iloc[290:])      # 10 bản ghi nằm ở cả hai tập


def test_unknown_attack_label_is_rejected(synthetic):
    bad = synthetic.copy()
    bad.loc[0, TARGET] = "Ransomware"
    with pytest.raises(SchemaError, match="Ransomware"):
        validate_frame(bad)


def test_label_contradicting_attack_cat_is_rejected(synthetic):
    bad = synthetic.copy()
    i = bad.index[bad[TARGET] == "Normal"][0]
    bad.loc[i, "label"] = 1                                             # Normal nhưng label = tấn công
    with pytest.raises(SchemaError, match="mâu thuẫn"):
        validate_frame(bad)


def test_text_in_numeric_column_is_rejected(synthetic):
    bad = synthetic.astype({"sbytes": object}).copy()
    bad.loc[3, "sbytes"] = "1e3; DROP TABLE flows"
    with pytest.raises(SchemaError, match="sbytes"):
        validate_frame(bad)


def test_empty_file_is_rejected(synthetic):
    with pytest.raises(SchemaError, match="rỗng"):
        validate_frame(synthetic.iloc[0:0])


def test_unseen_category_at_inference_does_not_crash(synthetic, tiny_cfg):
    """state = 'ACC'/'CLO' chỉ xuất hiện ở tập test chính thức; proto lạ có thể do kẻ tấn công tạo ra."""
    X, y = get_xy(validate_frame(synthetic))
    pipe = fit_pipeline(build_pipeline("lr", tiny_cfg, 0, None, 10), X, y, "lr", None)
    odd = X.iloc[:20].copy()
    odd["state"] = "ACC"
    odd["proto"] = "never-seen-proto"
    P = pipe.predict_proba(odd)
    assert P.shape == (20, 10) and np.all(np.isfinite(P)) and np.allclose(P.sum(axis=1), 1.0)


def test_missing_values_are_imputed_from_train_statistics(synthetic, tiny_cfg):
    X, y = get_xy(validate_frame(synthetic))
    pipe = fit_pipeline(build_pipeline("rf", tiny_cfg, 0, None, 10), X, y, "rf", None)
    holes = X.iloc[:20].copy()
    holes.loc[holes.index[:10], ["sbytes", "dur", "rate"]] = np.nan
    holes.loc[holes.index[10:], "service"] = None
    P = pipe.predict_proba(holes)
    assert np.all(np.isfinite(P))


def test_extreme_and_negative_values_stay_finite(synthetic, tiny_cfg):
    """Giá trị cực lớn (luồng dội bom) hoặc âm (lỗi thu thập) không được sinh NaN/inf."""
    assert np.all(np.isfinite(signed_log1p(np.array([-5.0, 0.0, 1e18]))))
    X, y = get_xy(validate_frame(synthetic))
    pipe = fit_pipeline(build_pipeline("lr", tiny_cfg, 0, None, 10), X, y, "lr", None)
    wild = X.iloc[:5].copy()
    wild["sbytes"] = 1e15
    wild["dur"] = -3.0
    assert np.all(np.isfinite(pipe.predict_proba(wild)))


def test_infinite_input_is_treated_as_missing(synthetic):
    bad = synthetic.copy()
    bad["sload"] = bad["sload"].astype(float)
    bad.loc[0, "sload"] = np.inf
    out = validate_frame(bad)
    assert np.isnan(out.loc[0, "sload"])                                # inf -> NaN -> được điền trung vị của train
    Xt = make_preprocessor(min_frequency=5).fit(out[FEATURES]).transform(out[FEATURES])
    assert np.all(np.isfinite(Xt))
