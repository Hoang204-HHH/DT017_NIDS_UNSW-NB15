"""Đo độ trễ suy luận của TOÀN BỘ pipeline (tiền xử lý + mô hình + hiệu chuẩn), tính bằng mili-giây.

Hai chế độ:
  * từng luồng (batch = 1): mô phỏng cảnh báo trực tuyến, báo trung vị và phân vị 95;
  * theo lô (batch = 1.024): mô phỏng xử lý gom, báo micro-giây mỗi luồng và số luồng/giây.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd


def measure_latency(predict_proba, X: pd.DataFrame, single_repeats: int = 300, batch_size: int = 1024,
                    batch_repeats: int = 5, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(X)

    # Làm nóng: lần gọi đầu thường chậm do cấp phát bộ nhớ / khởi tạo luồng.
    predict_proba(X.iloc[:1])
    predict_proba(X.iloc[: min(batch_size, n)])

    single = np.empty(single_repeats)
    for i, row in enumerate(rng.integers(0, n, size=single_repeats)):
        one = X.iloc[row:row + 1]
        t0 = time.perf_counter()
        predict_proba(one)
        single[i] = (time.perf_counter() - t0) * 1e3

    per_flow = []
    for _ in range(batch_repeats):
        start = int(rng.integers(0, max(n - batch_size, 1)))
        batch = X.iloc[start:start + batch_size]
        t0 = time.perf_counter()
        predict_proba(batch)
        per_flow.append((time.perf_counter() - t0) / len(batch))
    per_flow_s = float(np.median(per_flow))

    return {
        "single_median_ms": float(np.median(single)),
        "single_p95_ms": float(np.percentile(single, 95)),
        "batch_size": int(batch_size),
        "batch_us_per_flow": per_flow_s * 1e6,
        "batch_flows_per_s": 1.0 / per_flow_s,
    }
