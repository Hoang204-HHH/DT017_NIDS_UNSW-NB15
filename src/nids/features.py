"""Tiền xử lý "theo split": mọi thống kê được học bằng ``fit`` trên phần train của từng lần chia.

ColumnTransformer nằm trong cùng một ``Pipeline`` với mô hình, nên validation/test chỉ đi qua
``transform`` - không thể vô tình học trung vị, độ lệch chuẩn hay bảng mã từ dữ liệu đánh giá.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC


def signed_log1p(x):
    """sign(x) * log(1 + |x|): nén đuôi dài, an toàn cả khi gặp giá trị âm ngoài dự kiến."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def make_preprocessor(
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
    use_log: bool = True,
    min_frequency: int = 20,
) -> ColumnTransformer:
    numeric = list(NUMERIC if numeric is None else numeric)
    categorical = list(CATEGORICAL if categorical is None else categorical)

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if use_log:
        num_steps.append(("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")))
    num_steps.append(("scale", StandardScaler()))

    cat_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="-")),
        # Giá trị chưa gặp lúc huấn luyện (vd. state = 'ACC', 'CLO' chỉ có ở test) rơi vào nhóm
        # "infrequent" thay vì làm hỏng suy luận.
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                 sparse_output=False, dtype=np.float32)),
    ]
    return ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", Pipeline(cat_steps), categorical)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
