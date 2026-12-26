"""Ghi bổ sung vào MLflow những lần chạy đã có result.json nhưng chưa có trong results/mlruns.

Dùng khi một phần ma trận thí nghiệm được chạy lúc MLflow chưa cài xong, hoặc sau khi sao chép results/raw
sang máy khác. Không huấn luyện lại, chỉ đọc result.json rồi ghi tham số/chỉ số/tệp kết quả vào MLflow.

    python scripts/backfill_mlflow.py
    mlflow ui --backend-store-uri results/mlruns        # xem bảng so sánh các lần chạy
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mlflow  # noqa: E402

from nids.config import load_config  # noqa: E402
from nids.experiment import _mlflow_log  # noqa: E402

EXPERIMENT = "DT017-NIDS-UNSW-NB15"


def main() -> int:
    cfg = load_config()
    mlflow.set_tracking_uri((ROOT / cfg["results_dir"] / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    known = set(mlflow.search_runs(experiment_names=[EXPERIMENT], output_format="list") and
                [r.info.run_name for r in mlflow.search_runs(experiment_names=[EXPERIMENT], output_format="list")])
    added = 0
    for path in sorted((ROOT / cfg["results_dir"] / "raw").glob("*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["run_id"] in known:
            continue
        _mlflow_log(cfg, result["run_id"], result, path, enabled=True)
        added += 1
        print(f"đã ghi {result['run_id']}")
    print(f"MLflow: {len(known)} lần chạy có sẵn, ghi thêm {added}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
