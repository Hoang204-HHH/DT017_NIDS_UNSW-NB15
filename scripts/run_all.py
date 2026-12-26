"""Chạy toàn bộ thực nghiệm bằng một lệnh: dữ liệu, kiểm thử, mọi thí nghiệm, bảng, hình, demo dòng lệnh.

    python scripts/run_all.py                      # chỉ chạy phần còn thiếu, rồi dựng lại bảng và hình
    python scripts/run_all.py --force              # huấn luyện lại tất cả
    python scripts/run_all.py --force --from ref   # như trên nhưng bắt đầu từ bước ref
    python scripts/run_all.py --dry-run            # chỉ in danh sách bước

Các bước chạy lần lượt vì máy 8 GB RAM không đủ để chạy song song; bước nào lỗi thì dừng ở đó.
Bước bench (đo thời gian, độ trễ) không bị --force chạy lại, vì số đo thời gian mỗi lần mỗi khác và sẽ lệch
với bảng chi phí đã lưu. Muốn đo lại thì thêm --bench.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
SEEDS3 = ["--seeds", "11", "22", "33"]
NO_TTL = ["--drop-features", "sttl", "dttl", "ct_state_ttl"]


def exp(*args: str) -> list[str]:
    return ["-m", "nids.experiment", *args]


def build_steps(force: bool, bench: bool) -> list[dict]:
    """Mỗi bước: tên, mô tả, các lệnh; `redo` là tệp kết quả phải dời đi thì mô-đun mới chịu chạy lại."""
    f = ["--force"] if force else []
    download = []
    if not all((RAW / n).exists() for n in ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv")):
        download.append(["scripts/download_data.py"])
    if not all((RAW / f"UNSW-NB15_{i}.csv").exists() for i in range(1, 5)):
        download.append(["scripts/download_data.py", "--full"])
    if not any((RAW / "toniot").glob("*.csv")):
        download.append(["scripts/download_data.py", "--toniot"])

    def once(output: str, module: str) -> list[list[str]]:
        return [] if (RES / output).exists() and not force else [["-m", module]]

    return [
        {"name": "data", "what": "tải dữ liệu còn thiếu, đối chiếu SHA-256", "cmds": [*download, ["scripts/download_data.py", "--verify"]]},
        {"name": "tests", "what": "kiểm thử", "cmds": [["-m", "pytest", "-q", "--junitxml=results/tests_junit.xml"]]},
        {"name": "main", "what": "ma trận chính: 3 mô hình x 2 biến thể x 5 seed", "cmds": [exp(*f)]},
        {"name": "ref", "what": "5 mô hình đối chứng", "cmds": [exp("--tag", "ref", "--models", "dt", "nb", "knn", "ada", "mlp", "--variants", "base", *SEEDS3, *f)]},
        {"name": "protocols", "what": "so sánh giao thức đánh giá (bước lâu nhất)", "cmds": [["-m", "nids.protocols"]], "redo": "protocols/protocol_runs.json"},
        {"name": "no_ttl", "what": "ablation bỏ đặc trưng TTL", "cmds": [exp("--tag", "no_ttl", *NO_TTL, "--variants", "base", *SEEDS3, *f)]},
        {"name": "explain", "what": "độ quan trọng đặc trưng", "cmds": once("tables/permutation_importance.csv", "nids.explain")},
        {"name": "shift", "what": "lệch phân phối train-test", "cmds": once("tables/shift.csv", "nids.shift")},
        {"name": "bench", "what": "đo chi phí, độ trễ", "cmds": [exp("--tag", "bench", *SEEDS3, *(["--force"] if bench else []))]},
        {"name": "fulldata", "what": "bộ đầy đủ 2,54 triệu bản ghi", "cmds": [["-m", "nids.fulldata"]], "redo": "fulldata/fulldata_runs.json"},
        {"name": "toniot", "what": "bộ dữ liệu thứ hai TON_IoT", "cmds": [["-m", "nids.toniot"]], "redo": "toniot/toniot_runs.json"},
        {"name": "tables", "what": "bảng tổng hợp, kiểm định, AUPRC, DCA", "cmds": [["-m", "nids.aggregate"], ["-m", "nids.curves"], ["-m", "nids.audit"]]},
        {"name": "figures", "what": "hình", "cmds": [["-m", "nids.figures"]]},
        {"name": "demo", "what": "demo dòng lệnh", "cmds": [["-m", "nids.demo", "--model", "xgb", "--n", "15"]]},
    ]


def other_run() -> str | None:
    """Tìm một tiến trình thí nghiệm khác đang chạy (tránh hết RAM và ghi đè lẫn nhau)."""
    me = psutil.Process()
    mine = {me.pid, *(p.pid for p in me.parents())}
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        cmd = p.info["cmdline"] or []
        if p.info["pid"] in mine or "python" not in (p.info["name"] or "").lower():
            continue
        if any(a.startswith("nids.") or a.replace("\\", "/").endswith("scripts/run_all.py") for a in cmd):
            return f"PID {p.info['pid']}: {' '.join(cmd[1:])}"
    return None


def run_step(step: dict, force: bool, env: dict) -> int:
    """Chạy các lệnh của một bước. Khi --force, kết quả cũ được giữ tạm và trả lại nếu bước không chạy xong."""
    old = RES / step["redo"] if force and "redo" in step else None
    keep = old.with_suffix(".json.bak") if old else None
    if old and old.exists():
        old.replace(keep)
    code = 1
    try:
        for cmd in step["cmds"]:
            code = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env).returncode
            if code:
                break
        return code
    finally:
        if keep and keep.exists():
            if code == 0:
                keep.unlink()
            else:
                keep.replace(old)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    names = [s["name"] for s in build_steps(False, False)]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="huấn luyện lại tất cả (trừ bench)")
    ap.add_argument("--bench", action="store_true", help="đo lại chi phí, độ trễ; bảng chi phí sẽ thay đổi")
    ap.add_argument("--from", dest="start", choices=names, default=names[0], help="bắt đầu từ bước này")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in các bước, không chạy")
    args = ap.parse_args(argv)

    steps = build_steps(args.force, args.bench)[names.index(args.start):]
    if not args.dry_run and (busy := other_run()):
        print(f"Đang có thí nghiệm khác chạy ({busy}). Hãy đợi nó xong rồi chạy lại lệnh này.")
        return 1

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    t_all = time.perf_counter()
    for i, step in enumerate(steps, 1):
        print(f"\n=== [{i}/{len(steps)}] {step['name']}: {step['what']}", flush=True)
        if args.dry_run or not step["cmds"]:
            print("\n".join("    python " + " ".join(c) for c in step["cmds"]) or "    đã có kết quả, bỏ qua")
            continue
        t0 = time.perf_counter()
        try:
            code = run_step(step, args.force, env)
        except KeyboardInterrupt:
            code = 130
        if code:
            extra = " --force" if args.force else ""
            print(f"\nDừng ở bước {step['name']} (mã {code}). Chạy tiếp: python scripts/run_all.py{extra} --from {step['name']}")
            return code
        print(f"--- {step['name']} xong sau {(time.perf_counter() - t0) / 60:.1f} phút", flush=True)
    if not args.dry_run:
        print(f"\nHoàn tất sau {(time.perf_counter() - t_all) / 60:.1f} phút. Bảng: results/tables, hình: results/figures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
