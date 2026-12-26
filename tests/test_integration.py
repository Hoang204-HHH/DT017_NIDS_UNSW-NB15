"""Integration test: từ đọc CSV đến xuất bảng điểm, trên dữ liệu tổng hợp nhỏ (không cần mạng, ~10 giây).

Ghi hai CSV giả lập đúng schema vào thư mục tạm, chạy experiment -> aggregate -> demo y như người dùng.
"""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from nids import aggregate, experiment
from nids.config import ROOT
from nids.data import CLASSES
from conftest import make_synthetic, needs_real_data, REAL_TEST, REAL_TRAIN


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Một "dự án" thu nhỏ: dữ liệu tổng hợp + cấu hình rút gọn, kết quả ghi vào thư mục tạm."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    train = make_synthetic(n_per_class=80, seed=1)
    test = make_synthetic(n_per_class=40, seed=2)
    test = pd.concat([test, train.iloc[:30]], ignore_index=True)          # cài trùng chéo để pipeline phải xử lý
    train = pd.concat([train, train.iloc[:50]], ignore_index=True)        # cài bản ghi trùng
    train.to_csv(raw / "train.csv", index=False)
    test.to_csv(raw / "test.csv", index=False)

    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg["seeds"], cfg["primary_seed"] = [1, 2], 1
    cfg["data"].update(train_file="train.csv", test_file="test.csv")
    cfg["preprocess"]["min_category_frequency"] = 5
    cfg["models"]["lr"]["max_iter"] = 300
    cfg["models"]["rf"]["n_estimators"] = 15
    cfg["models"]["xgb"]["n_estimators"] = 15
    cfg["evaluation"].update(bootstrap_resamples=50)
    cfg["evaluation"]["latency"].update(single_flow_repeats=5, batch_size=64)
    cfg["n_jobs"] = 1
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    for module in (experiment, aggregate):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    return tmp_path, path


def test_end_to_end_csv_to_score_tables(sandbox):
    pytest.importorskip("xgboost")
    root, cfg_path = sandbox
    assert experiment.main(["--config", str(cfg_path), "--no-mlflow"]) == 0
    assert aggregate.main(["--config", str(cfg_path), "--auc-resamples", "20"]) == 0

    report = json.loads((root / "results" / "data_cleaning_report.json").read_text(encoding="utf-8"))
    assert report["duplicate_rows_removed"]["train"] == 50
    assert report["cross_overlap_train_rows_removed"] == 30

    runs = pd.read_csv(root / "results" / "tables" / "runs.csv")
    assert len(runs) == 3 * 2 * 2                                       # 3 mô hình x 2 biến thể x 2 seed
    assert runs["macro_f1"].between(0, 1).all() and runs["roc_auc_ovr_macro"].between(0.5, 1).all()
    assert runs["macro_f1"].mean() > 0.8                                # các cụm tổng hợp tách nhau rõ
    assert {f"recall_{c}" for c in CLASSES} <= set(runs.columns)

    main = pd.read_csv(root / "results" / "tables" / "main_metrics.csv")
    assert list(main["n_seeds"]) == [2] * 6
    for name in ("per_class_recall", "calibration", "alert", "cost", "bootstrap_ci", "paired_bootstrap", "mcnemar", "auc_ci"):
        assert (root / "results" / "tables" / f"{name}.csv").stat().st_size > 0

    one = json.loads((root / "results" / "raw" / "xgb-base-s1" / "result.json").read_text(encoding="utf-8"))
    assert one["leakage_overlaps"] == {"fit&val": 0, "fit&test": 0, "val&test": 0}
    assert np.array(one["test"]["confusion_matrix"]).sum() == one["n_test"]
    assert (root / "results" / "raw" / "xgb-base-s1" / "model.joblib").exists()       # seed chính lưu mô hình cho demo
    assert not (root / "results" / "raw" / "xgb-base-s2" / "model.joblib").exists()


def test_reference_models_run_on_same_pipeline(sandbox):
    """Nhóm mô hình đối chứng (tag ref) chạy cùng pipeline và vào bảng reference_models.csv cạnh 3 mô hình chính."""
    pytest.importorskip("xgboost")
    root, cfg_path = sandbox
    assert experiment.main(["--config", str(cfg_path), "--no-mlflow", "--variants", "base", "--seeds", "1"]) == 0
    assert experiment.main(["--config", str(cfg_path), "--no-mlflow", "--tag", "ref", "--variants", "base", "--seeds", "1",
                            "--models", "dt", "nb", "knn", "ada", "mlp"]) == 0
    assert aggregate.main(["--config", str(cfg_path), "--auc-resamples", "10"]) == 0
    ref = pd.read_csv(root / "results" / "tables" / "reference_models.csv")
    assert set(ref["model"]) == {"lr", "rf", "xgb", "dt", "nb", "knn", "ada", "mlp"}
    assert set(ref.loc[ref.model.isin(["dt", "nb", "knn", "ada", "mlp"]), "group"]) == {"đối chứng"}
    assert ref["macro_f1_mean"].between(0, 1).all()
    main = pd.read_csv(root / "results" / "tables" / "runs.csv")
    assert set(main["model"]) == {"lr", "rf", "xgb"}                    # lần chạy có tag không lẫn vào bảng chính


def test_reference_models_reject_class_weight(tiny_cfg):
    from nids.models import make_classifier

    with pytest.raises(ValueError, match="đối chứng"):
        make_classifier("knn", {"n_neighbors": 5}, 0, "balanced", 1, 10)


def test_rerun_is_resumable_and_reproducible(sandbox):
    root, cfg_path = sandbox
    argv = ["--config", str(cfg_path), "--no-mlflow", "--models", "lr", "--variants", "base", "--seeds", "1"]
    experiment.main(argv)
    first = json.loads((root / "results" / "raw" / "lr-base-s1" / "result.json").read_text(encoding="utf-8"))
    experiment.main(argv)                                                # lần 2: bỏ qua vì đã có kết quả
    experiment.main(argv + ["--force"])                                  # lần 3: chạy lại từ đầu
    again = json.loads((root / "results" / "raw" / "lr-base-s1" / "result.json").read_text(encoding="utf-8"))
    assert again["test"]["confusion_matrix"] == first["test"]["confusion_matrix"]
    assert again["test"]["macro_f1"] == first["test"]["macro_f1"]


@needs_real_data
def test_real_files_match_published_counts_and_manifest():
    """Hai tệp chính thức phải đúng số bản ghi UNSW công bố và đúng SHA-256 trong manifest."""
    import hashlib

    manifest = {f["name"]: f for f in json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))["files"]}
    for path, rows in ((REAL_TRAIN, 175_341), (REAL_TEST, 82_332)):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.name]["sha256"]
        assert sum(1 for _ in path.open("rb")) - 1 == rows


@needs_real_data
def test_real_protocol_has_no_leakage():
    from nids.data import assert_no_leakage, clean_partitions, load_csv, split_train_val

    train, test, rep = clean_partitions(load_csv(REAL_TRAIN), load_csv(REAL_TEST))
    fit, val = split_train_val(train, seed=11)
    assert assert_no_leakage(fit=fit, val=val, test=test) == {"fit&val": 0, "fit&test": 0, "val&test": 0}
    assert rep.cross_overlap_train_rows_removed > 0 and len(test) == 55_945
    assert set(val["attack_cat"]) == set(CLASSES)
