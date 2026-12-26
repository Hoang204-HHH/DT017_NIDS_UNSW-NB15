"""DT017 - Baseline NIDS đa lớp trên UNSW-NB15 (pipeline chống rò rỉ, LR / RF / XGBoost)."""
import os

# joblib/loky dò số nhân vật lý bằng lệnh `wmic`, lệnh này không còn trên Windows 11 nên sinh cảnh báo dài dòng (vô hại).
# Khai báo sẵn số nhân logic để log sạch; không ảnh hưởng kết quả.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

__version__ = "1.0.0"
