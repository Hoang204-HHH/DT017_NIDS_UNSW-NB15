"""Unit test: tiền xử lý chỉ học từ phần train ("theo split")."""
import numpy as np

from nids.data import FEATURES, NUMERIC, get_xy, validate_frame
from nids.features import make_preprocessor, signed_log1p
from conftest import make_synthetic


def test_scaler_statistics_come_from_fit_data_only():
    train = validate_frame(make_synthetic(seed=1))
    other = validate_frame(make_synthetic(seed=2))
    other["sbytes"] = other["sbytes"] * 1000.0                 # tập đánh giá bị lệch mạnh
    prep = make_preprocessor(min_frequency=5).fit(train[FEATURES])
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    expected_mean = signed_log1p(train[NUMERIC].to_numpy()).mean(axis=0)
    assert np.allclose(scaler.mean_, expected_mean)            # không bị dữ liệu "other" kéo lệch
    assert abs(prep.transform(train[FEATURES])[:, :len(NUMERIC)].mean()) < 1e-6
    shifted = prep.transform(other[FEATURES])[:, NUMERIC.index("sbytes")]
    assert shifted.mean() > 3                                  # độ lệch của tập khác vẫn còn nguyên => không refit


def test_transform_is_deterministic_and_keeps_row_count():
    X, _ = get_xy(validate_frame(make_synthetic(seed=3)))
    prep = make_preprocessor(min_frequency=5).fit(X)
    a, b = prep.transform(X), prep.transform(X)
    assert a.shape[0] == len(X) and np.array_equal(a, b)


def test_rare_categories_are_grouped():
    df = validate_frame(make_synthetic(seed=4))
    df.loc[df.index[:3], "proto"] = ["rare-a", "rare-b", "rare-c"]
    prep = make_preprocessor(min_frequency=5).fit(df[FEATURES])
    names = list(prep.get_feature_names_out())
    assert "proto_infrequent_sklearn" in names
    assert not any("rare-" in n for n in names)
