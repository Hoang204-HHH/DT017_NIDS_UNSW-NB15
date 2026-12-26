"""Unit test: schema, loại trùng, cắt trùng chéo train-test, tách validation theo nhóm."""
import numpy as np
import pandas as pd
import pytest

from nids.data import (CLASSES, FEATURES, TARGET, SchemaError, assert_no_leakage, clean_partitions, count_conflicts,
                       deduplicate, feature_hash, get_xy, normalise_labels, split_train_val, validate_frame)
from conftest import make_synthetic


def test_validate_accepts_official_schema(synthetic):
    out = validate_frame(synthetic)
    assert list(out[FEATURES].columns) == FEATURES
    assert set(out[TARGET]) == set(CLASSES)


def test_label_aliases_are_normalised():
    s = normalise_labels(pd.Series([" Backdoors ", "backdoor", "Normal", None, " Fuzzers"]))
    assert s.tolist() == ["Backdoor", "Backdoor", "Normal", "Normal", "Fuzzers"]


def test_deduplicate_removes_exact_copies_only(synthetic):
    df = validate_frame(synthetic)
    doubled = pd.concat([df, df.iloc[:25]], ignore_index=True)
    out, removed = deduplicate(doubled)
    assert removed == 25 and len(out) == len(df)


def test_same_features_with_other_label_is_conflict_not_duplicate(synthetic):
    df = validate_frame(synthetic)
    twin = df.iloc[[0]].copy()
    twin[TARGET] = "Worms" if df.iloc[0][TARGET] != "Worms" else "DoS"
    both = pd.concat([df, twin], ignore_index=True)
    out, removed = deduplicate(both)
    assert removed == 0                     # nhãn khác nhau => không coi là trùng hoàn toàn
    assert count_conflicts(out) == 1        # nhưng được đếm là mâu thuẫn nhãn


def test_cross_split_overlap_is_removed_from_train_not_test():
    train = validate_frame(make_synthetic(seed=1))
    test = validate_frame(make_synthetic(seed=2))
    test = pd.concat([test, train.iloc[:40]], ignore_index=True)        # cài 40 bản ghi train vào test
    clean_train, clean_test, rep = clean_partitions(train, test)
    assert rep.cross_overlap_train_rows_removed == 40
    assert len(clean_test) == len(test)                                 # test giữ nguyên
    assert not set(feature_hash(clean_train)) & set(feature_hash(clean_test))


def test_id_change_does_not_hide_a_duplicate(synthetic):
    df = validate_frame(synthetic)
    copy = df.iloc[:10].copy()
    copy["id"] = copy["id"] + 10_000                                    # khác id, cùng nội dung
    out, removed = deduplicate(pd.concat([df, copy], ignore_index=True))
    assert removed == 10


def test_group_split_has_no_shared_feature_vectors_and_keeps_all_classes(synthetic):
    df = validate_frame(synthetic)
    twin = df.iloc[:30].copy()
    twin[TARGET] = np.where(twin[TARGET] == "DoS", "Exploits", "DoS")    # cùng đặc trưng, khác nhãn
    df = pd.concat([df, twin], ignore_index=True)
    fit, val = split_train_val(df, seed=7, val_fraction=0.2)
    assert len(fit) + len(val) == len(df)
    assert assert_no_leakage(fit=fit, val=val) == {"fit&val": 0}
    assert set(fit[TARGET]) == set(CLASSES) and set(val[TARGET]) == set(CLASSES)


def test_split_is_reproducible_for_a_seed_and_changes_with_seed(synthetic):
    df = validate_frame(synthetic)
    a1, _ = split_train_val(df, seed=11)
    a2, _ = split_train_val(df, seed=11)
    b, _ = split_train_val(df, seed=22)
    assert a1["id"].tolist() == a2["id"].tolist()
    assert a1["id"].tolist() != b["id"].tolist()


def test_get_xy_returns_only_the_42_features(synthetic):
    X, y = get_xy(validate_frame(synthetic))
    assert list(X.columns) == FEATURES and len(FEATURES) == 42
    assert y.min() == 0 and y.max() == len(CLASSES) - 1


def test_missing_column_is_reported_by_name(synthetic):
    with pytest.raises(SchemaError, match="sttl"):
        validate_frame(synthetic.drop(columns=["sttl"]))
