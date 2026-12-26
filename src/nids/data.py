"""Đọc UNSW-NB15, kiểm tra schema, loại trùng, chặn rò rỉ train-test và tách validation.

Nguyên tắc: mọi thao tác "nhìn" dữ liệu để học thống kê (điền thiếu, mã hóa, chuẩn hóa, trọng số lớp)
đều diễn ra SAU khi tách tập và chỉ trên phần train - xem ``features.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Thứ tự lớp cố định cho mọi bảng, hình và ma trận nhầm lẫn.
CLASSES: list[str] = [
    "Normal", "Generic", "Exploits", "Fuzzers", "DoS",
    "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
NORMAL_ID = CLASS_TO_ID["Normal"]

TARGET = "attack_cat"
FORBIDDEN = ("id", "label", "attack_cat")          # không bao giờ được vào ma trận đặc trưng
CATEGORICAL = ("proto", "service", "state")

# 42 đặc trưng của hai tệp chia sẵn (theo đúng thứ tự cột trong CSV chính thức).
FEATURES: list[str] = [
    "dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit", "swin", "stcpb", "dtcpb",
    "dwin", "tcprtt", "synack", "ackdat", "smean", "dmean", "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports",
]
NUMERIC: list[str] = [c for c in FEATURES if c not in CATEGORICAL]

_LABEL_ALIASES = {"backdoors": "Backdoor", "backdoor": "Backdoor", "normal": "Normal", "": "Normal"}


class SchemaError(ValueError):
    """CSV thiếu cột, sai kiểu hoặc có nhãn lạ."""


class LeakageError(AssertionError):
    """Phát hiện đường rò rỉ: cột cấm trong đặc trưng hoặc vector đặc trưng trùng giữa các tập."""


def normalise_labels(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str).str.strip()
    lowered = s.str.lower()
    s = s.where(~lowered.isin(_LABEL_ALIASES), lowered.map(_LABEL_ALIASES))
    return s


def validate_frame(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Kiểm tra schema và ép kiểu. Trả về bản sao chỉ gồm các cột dùng được."""
    if len(df) == 0:
        raise SchemaError("Tệp dữ liệu rỗng (0 bản ghi).")
    df = df.rename(columns=lambda c: str(c).strip())
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise SchemaError(f"Thiếu {len(missing)} cột đặc trưng: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if require_target and TARGET not in df.columns:
        raise SchemaError(f"Thiếu cột nhãn '{TARGET}'.")

    out = df.copy()
    for c in CATEGORICAL:
        out[c] = out[c].astype("string").str.strip().astype(object)
    for c in NUMERIC:
        col = pd.to_numeric(out[c], errors="coerce")
        bad = int(col.isna().sum() - out[c].isna().sum())
        if bad:
            raise SchemaError(f"Cột số '{c}' có {bad} giá trị không phải số.")
        out[c] = col.replace([np.inf, -np.inf], np.nan).astype(np.float64)

    if TARGET in out.columns:
        out[TARGET] = normalise_labels(out[TARGET])
        unknown = sorted(set(out[TARGET]) - set(CLASSES))
        if unknown:
            raise SchemaError(f"Nhãn không thuộc 10 lớp UNSW-NB15: {unknown}")
    if "label" in out.columns and TARGET in out.columns:
        inconsistent = int(((out["label"] == 0) != (out[TARGET] == "Normal")).sum())
        if inconsistent:
            raise SchemaError(f"{inconsistent} bản ghi có 'label' mâu thuẫn với '{TARGET}'.")
    return out


def load_csv(path: str | Path, require_target: bool = True) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}. Hãy chạy: python scripts/download_data.py")
    return validate_frame(pd.read_csv(path, low_memory=False), require_target=require_target)


def feature_hash(df: pd.DataFrame) -> pd.Series:
    """Băm 64-bit của vector 42 đặc trưng (không gồm id/nhãn). Hai bản ghi cùng nội dung => cùng mã."""
    return pd.util.hash_pandas_object(df[FEATURES], index=False)


def get_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Tách (X, y). X chỉ chứa 42 đặc trưng; cột cấm không thể lọt vào."""
    X = df[FEATURES].copy()
    assert_no_forbidden(X.columns)
    y = df[TARGET].map(CLASS_TO_ID).to_numpy(dtype=np.int64)
    return X, y


def assert_no_forbidden(columns) -> None:
    leaked = [c for c in columns if c in FORBIDDEN]
    if leaked:
        raise LeakageError(f"Cột cấm xuất hiện trong đặc trưng: {leaked}")


@dataclass
class CleaningReport:
    """Số liệu trước/sau làm sạch."""
    raw_rows: dict[str, int] = field(default_factory=dict)
    missing_cells: dict[str, int] = field(default_factory=dict)
    duplicate_rows_removed: dict[str, int] = field(default_factory=dict)
    conflicting_feature_vectors: dict[str, int] = field(default_factory=dict)
    cross_overlap_unique_vectors: int = 0
    cross_overlap_train_rows_removed: int = 0
    raw_test_rows_seen_in_raw_train: int = 0
    final_rows: dict[str, int] = field(default_factory=dict)
    class_counts_raw: dict[str, dict[str, int]] = field(default_factory=dict)
    class_counts_final: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _class_counts(df: pd.DataFrame) -> dict[str, int]:
    vc = df[TARGET].value_counts()
    return {c: int(vc.get(c, 0)) for c in CLASSES}


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Bỏ bản ghi trùng hoàn toàn (42 đặc trưng + nhãn), giữ bản đầu tiên."""
    keep = ~df.duplicated(subset=FEATURES + [TARGET], keep="first")
    return df.loc[keep].reset_index(drop=True), int((~keep).sum())


def count_conflicts(df: pd.DataFrame) -> int:
    """Số vector đặc trưng xuất hiện với >= 2 nhãn khác nhau (nhiễu nhãn không thể phân biệt)."""
    tmp = pd.DataFrame({"h": feature_hash(df).to_numpy(), "y": df[TARGET].to_numpy()})
    return int((tmp.groupby("h")["y"].nunique() > 1).sum())


def clean_partitions(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    dedup: bool = True,
    remove_cross_overlap: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, CleaningReport]:
    """Làm sạch hai tập chia sẵn và cắt mọi vector đặc trưng trùng giữa train và test.

    Vector trùng bị bỏ khỏi TRAIN (không bỏ khỏi test) để tập test giữ nguyên vai trò "chưa từng thấy".
    """
    rep = CleaningReport()
    rep.raw_rows = {"train": len(train_raw), "test": len(test_raw)}
    rep.missing_cells = {
        "train": int(train_raw[FEATURES].isna().sum().sum()),
        "test": int(test_raw[FEATURES].isna().sum().sum()),
    }
    rep.class_counts_raw = {"train": _class_counts(train_raw), "test": _class_counts(test_raw)}
    rep.raw_test_rows_seen_in_raw_train = int(feature_hash(test_raw).isin(set(feature_hash(train_raw))).sum())

    train, test = train_raw.reset_index(drop=True), test_raw.reset_index(drop=True)
    if dedup:
        train, n_tr = deduplicate(train)
        test, n_te = deduplicate(test)
        rep.duplicate_rows_removed = {"train": n_tr, "test": n_te}
    else:
        rep.duplicate_rows_removed = {"train": 0, "test": 0}
    rep.conflicting_feature_vectors = {"train": count_conflicts(train), "test": count_conflicts(test)}

    h_train, h_test = feature_hash(train), feature_hash(test)
    shared = set(h_train) & set(h_test)
    rep.cross_overlap_unique_vectors = len(shared)
    if remove_cross_overlap and shared:
        mask = h_train.isin(shared).to_numpy()
        rep.cross_overlap_train_rows_removed = int(mask.sum())
        train = train.loc[~mask].reset_index(drop=True)

    rep.final_rows = {"train": len(train), "test": len(test)}
    rep.class_counts_final = {"train": _class_counts(train), "test": _class_counts(test)}
    return train, test, rep


def split_train_val(train: pd.DataFrame, seed: int, val_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tách validation theo NHÓM vector đặc trưng và phân tầng theo lớp.

    Hai bản ghi cùng đặc trưng (kể cả khi khác nhãn) luôn nằm cùng một phía, nên train và validation
    không chia sẻ vector đặc trưng nào - tương tự "cluster-intact split".
    """
    n_splits = int(round(1 / val_fraction))
    y = train[TARGET].map(CLASS_TO_ID).to_numpy()
    groups = feature_hash(train).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fit_idx, val_idx = next(sgkf.split(np.zeros(len(train)), y, groups))
    return train.iloc[fit_idx].reset_index(drop=True), train.iloc[val_idx].reset_index(drop=True)


def assert_no_leakage(**splits: pd.DataFrame) -> dict[str, int]:
    """Hậu kiểm: không cột cấm, không vector đặc trưng chung giữa bất kỳ hai tập nào."""
    hashes = {name: set(feature_hash(df)) for name, df in splits.items()}
    names = list(splits)
    overlaps: dict[str, int] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            n = len(hashes[a] & hashes[b])
            overlaps[f"{a}&{b}"] = n
            if n:
                raise LeakageError(f"{n} vector đặc trưng xuất hiện ở cả '{a}' và '{b}'.")
    return overlaps


def prepare_splits(cfg: dict, seed: int, root: Path) -> dict:
    """Từ CSV gốc tới ba tập (fit / val / test) cho một seed. Dùng chung cho mọi mô hình."""
    d = cfg["data"]
    train_raw = load_csv(root / d["raw_dir"] / d["train_file"])
    test_raw = load_csv(root / d["raw_dir"] / d["test_file"])
    train, test, report = clean_partitions(
        train_raw, test_raw, dedup=d["deduplicate"], remove_cross_overlap=d["remove_cross_split_overlap"]
    )
    fit, val = split_train_val(train, seed=seed, val_fraction=d["val_fraction"])
    overlaps = assert_no_leakage(fit=fit, val=val, test=test)
    return {"fit": fit, "val": val, "test": test, "report": report, "overlaps": overlaps}
