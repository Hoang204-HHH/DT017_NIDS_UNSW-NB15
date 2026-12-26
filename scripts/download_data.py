"""Tải UNSW-NB15 từ thư mục chia sẻ CHÍNH THỨC của UNSW và ghi manifest (nguồn, ngày tải, SHA-256).

Nguồn: liên kết "HERE" trên trang https://research.unsw.edu.au/projects/unsw-nb15-dataset
(thư mục SharePoint công khai của nhóm tác giả, không cần đăng nhập).

Cách dùng:
    python scripts/download_data.py            # hai tệp train/test chia sẵn (~46 MB)
    python scripts/download_data.py --full     # thêm 4 tệp gốc UNSW-NB15_1..4.csv (~560 MB)
    python scripts/download_data.py --toniot   # bộ dữ liệu thứ hai: TON_IoT (tệp mạng train_test_network.csv, ~30 MB)
    python scripts/download_data.py --verify   # chỉ đối chiếu SHA-256 với configs/checksums.json

TON_IoT: liên kết "HERE" trên trang https://research.unsw.edu.au/projects/toniot-datasets (cùng kho SharePoint
công khai của UNSW Canberra). Tệp được lưu vào data/raw/toniot/, manifest riêng: data/manifest_toniot.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"

DATASET_PAGE = "https://research.unsw.edu.au/projects/unsw-nb15-dataset"
SHARE_LINK = (
    "https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/"
    "EnuQZZn3XuNBjgfcUu4DIVMBLCHyoLHqOswirpOQifr1ag?e=gKWkLS"
)
SITE = "https://unsw-my.sharepoint.com/personal/z5025758_ad_unsw_edu_au"
SERVER_ROOT = "/personal/z5025758_ad_unsw_edu_au/Documents/UNSW-NB15 dataset"
LICENSE_NOTE = (
    "Free use of the UNSW-NB15 dataset for academic research purposes is hereby granted in "
    "perpetuity. Use for commercial purposes should be agreed by the authors. (Trích trang chính "
    "thức; yêu cầu trích dẫn các công trình của Moustafa & Slay được liệt kê trên trang.)"
)

TONIOT = {
    "dataset": "TON_IoT (Network, Train_Test)",
    "dataset_page": "https://research.unsw.edu.au/projects/toniot-datasets",
    "share_link": ("https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/"
                   "EvBTaetotpdGnW7rJQ8fCvYBh8063CNeY9W33MpRsarJaQ?e=yZlnxW"),
    "server_root": "/personal/z5025758_ad_unsw_edu_au/Documents/TON_IoT datasets",
    "license": ("Free use of the TON_IoT datasets for academic research purposes is hereby granted in perpetuity. "
                "Use for commercial purposes is allowable after asking the author, Dr Nour Moustafa, who has asserted "
                "his right under the Copyright. (Trích trang chính thức; trang yêu cầu trích dẫn các công bố mô tả bộ dữ liệu.)"),
    "files": [
        "Train_Test_datasets/Train_Test_Network_dataset/train_test_network.csv",
        "Description_stats_datasets/Description_stats_Network_dataset/Network Features-Description.xlsx",
        "Description_stats_datasets/Description_stats_Network_dataset/Statistics of Network Records.xlsx",
    ],
    "raw_dir": RAW_DIR / "toniot",
    "manifest": ROOT / "data" / "manifest_toniot.json",
    "version_note": "UNSW không đánh số phiên bản; dùng ngày sửa đổi tệp trên máy chủ + SHA-256 làm định danh.",
}

PARTITION_FILES = [
    "CSV Files/Training and Testing Sets/UNSW_NB15_training-set.csv",
    "CSV Files/Training and Testing Sets/UNSW_NB15_testing-set.csv",
    "CSV Files/NUSW-NB15_features.csv",
]
FULL_FILES = [f"CSV Files/UNSW-NB15_{i}.csv" for i in (1, 2, 3, 4)]
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def open_session(share_link: str = SHARE_LINK) -> requests.Session:
    """Mở liên kết chia sẻ để nhận cookie truy cập ẩn danh (FedAuth)."""
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    r = s.get(share_link, timeout=60)
    r.raise_for_status()
    if "FedAuth" not in s.cookies.get_dict():
        raise RuntimeError("Không nhận được cookie truy cập từ liên kết chia sẻ của UNSW.")
    return s


def remote_listing(s: requests.Session, rel_dir: str, server_root: str = SERVER_ROOT) -> dict[str, dict]:
    url = (
        f"{SITE}/_api/web/GetFolderByServerRelativeUrl('{quote(server_root + '/' + rel_dir)}')"
        "/Files?$select=Name,Length,TimeLastModified"
    )
    r = s.get(url, headers={"Accept": "application/json;odata=nometadata"}, timeout=60)
    r.raise_for_status()
    return {f["Name"]: f for f in r.json()["value"]}


def download(s: requests.Session, rel_path: str, dest: Path, expected: int, attempts: int = 30,
             server_root: str = SERVER_ROOT) -> None:
    """Tải có thử lại; nếu đứt giữa chừng thì tải tiếp bằng HTTP Range."""
    url = f"{SITE}/_layouts/15/download.aspx?SourceUrl={quote(server_root + '/' + rel_path, safe='')}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, attempts + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        if have >= expected:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with s.get(url, stream=True, timeout=(30, 90), headers=headers) as r:
                r.raise_for_status()
                if "text/html" in r.headers.get("Content-Type", ""):
                    raise RuntimeError(f"Máy chủ trả về trang HTML thay vì tệp dữ liệu: {rel_path}")
                resumed = have > 0 and r.status_code == 206
                with tmp.open("ab" if resumed else "wb") as f:
                    for block in r.iter_content(1 << 18):
                        f.write(block)
        except requests.RequestException as exc:  # gồm cả đứt giữa chừng (ChunkedEncodingError)
            got = tmp.stat().st_size if tmp.exists() else 0
            print(f"         đứt kết nối (lần {attempt}, đã có {got / 1e6:.1f} MB): {type(exc).__name__}")
            time.sleep(min(3 * attempt, 20))
    if not tmp.exists() or tmp.stat().st_size != expected:
        raise RuntimeError(f"Tải không hoàn tất: {rel_path}")
    tmp.replace(dest)


def verify() -> int:
    """Kiểm tra bản dữ liệu gốc, kể cả khi manifest cục bộ vừa được tạo lại."""
    checks = json.loads((ROOT / "configs" / "checksums.json").read_text(encoding="utf-8"))
    bad = 0
    for name, expected in checks.items():
        directory = TONIOT["raw_dir"] if name in {Path(p).name for p in TONIOT["files"]} else RAW_DIR
        path = directory / name
        if not path.is_file():
            if name in (Path(p).name for p in PARTITION_FILES[:2]):
                print(f"[THIẾU ] {name}")
                bad += 1
            else:
                print(f"[TÙY CHỌN] {name} chưa tải")
            continue
        ok = sha256_of(path) == expected
        print(f"[{'KHỚP  ' if ok else 'SAI   '}] {name}")
        bad += int(not ok)
    return bad


def fetch_toniot(force: bool) -> None:
    src = TONIOT
    src["raw_dir"].mkdir(parents=True, exist_ok=True)
    s = open_session(src["share_link"])
    old = {}
    if src["manifest"].exists():
        old = {f["name"]: f for f in json.loads(src["manifest"].read_text(encoding="utf-8"))["files"]}
    records = dict(old)
    for rel in src["files"]:
        rel_dir, name = rel.rsplit("/", 1)
        meta = remote_listing(s, rel_dir, src["server_root"])[name]
        dest = src["raw_dir"] / name
        if dest.exists() and not force and dest.stat().st_size == int(meta["Length"]):
            print(f"[có sẵn] {name}")
        else:
            print(f"[tải   ] {name} ({int(meta['Length']) / 1e6:.1f} MB)")
            download(s, rel, dest, int(meta["Length"]), server_root=src["server_root"])
        size = dest.stat().st_size
        keep_date = name in old and not force and old[name].get("bytes") == size
        records[name] = {
            "name": name, "remote_path": f"{src['server_root']}/{rel}", "bytes": size, "sha256": sha256_of(dest),
            "remote_last_modified_utc": meta["TimeLastModified"],
            "downloaded_utc": old[name]["downloaded_utc"] if keep_date
            else dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    manifest = {k: src[k] for k in ("dataset", "dataset_page", "share_link", "version_note", "license")}
    manifest["files"] = sorted(records.values(), key=lambda x: x["name"])
    src["manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi {src['manifest'].relative_to(ROOT)} ({len(records)} tệp).")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="tải thêm 4 tệp gốc 2,54 triệu bản ghi")
    ap.add_argument("--toniot", action="store_true", help="tải bộ dữ liệu thứ hai TON_IoT (tệp mạng train/test)")
    ap.add_argument("--verify", action="store_true", help="chỉ kiểm tra SHA-256 theo cấu hình gốc")
    ap.add_argument("--force", action="store_true", help="tải lại dù tệp đã tồn tại")
    args = ap.parse_args()

    if args.verify:
        return 1 if verify() else 0
    if args.toniot:
        fetch_toniot(args.force)
        return 0

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    wanted = PARTITION_FILES + (FULL_FILES if args.full else [])
    s = open_session()
    listings: dict[str, dict[str, dict]] = {}

    old = {}
    if MANIFEST.exists():
        old = {f["name"]: f for f in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]}

    records = dict(old)
    for rel in wanted:
        rel_dir, name = rel.rsplit("/", 1)
        if rel_dir not in listings:
            listings[rel_dir] = remote_listing(s, rel_dir)
        meta = listings[rel_dir][name]
        dest = RAW_DIR / name
        if dest.exists() and not args.force and dest.stat().st_size == int(meta["Length"]):
            print(f"[có sẵn] {name}")
        else:
            print(f"[tải   ] {name} ({int(meta['Length']) / 1e6:.1f} MB)")
            download(s, rel, dest, int(meta["Length"]))
        size = dest.stat().st_size
        if size != int(meta["Length"]):
            raise RuntimeError(f"{name}: kích thước {size} khác máy chủ {meta['Length']}")
        records[name] = {
            "name": name,
            "remote_path": f"{SERVER_ROOT}/{rel}",
            "bytes": size,
            "sha256": sha256_of(dest),
            "remote_last_modified_utc": meta["TimeLastModified"],
            "downloaded_utc": old.get(name, {}).get("downloaded_utc")
            if (name in old and not args.force and old[name].get("bytes") == size)
            else dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    manifest = {
        "dataset": "UNSW-NB15",
        "dataset_page": DATASET_PAGE,
        "share_link": SHARE_LINK,
        "page_last_updated": "02 June 2021 (ghi trên trang chính thức)",
        "version_note": "UNSW không đánh số phiên bản; dùng ngày sửa đổi tệp trên máy chủ + SHA-256 làm định danh.",
        "license": LICENSE_NOTE,
        "files": sorted(records.values(), key=lambda x: x["name"]),
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi {MANIFEST.relative_to(ROOT)} ({len(records)} tệp).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
