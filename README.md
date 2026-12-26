# So sánh các mô hình phân loại đa lớp trong phát hiện xâm nhập mạng

**Đồ án cuối kỳ môn An toàn và bảo mật hệ thống thông tin** · DT017

Mô hình nào phân biệt tốt nhất các họ tấn công mạng? Khi ưu tiên nhận diện những họ tấn công ít gặp, người quản trị phải xử lý thêm bao nhiêu cảnh báo nhầm?

Đồ án so sánh Logistic Regression, Random Forest và XGBoost trên bộ dữ liệu UNSW-NB15. Dựa trên 42 đặc trưng của mỗi luồng mạng, mô hình dự đoán một trong mười nhãn gồm `Normal` (lưu lượng bình thường) và chín họ tấn công. Chương trình cũng tính xác suất tấn công để quyết định có phát cảnh báo hay không.

[Danh mục 15 hình và 29 bảng](assets/index.csv) · [Hình và sơ đồ](assets/figures/) · [Bảng kết quả](assets/tables/) · [Số liệu thực nghiệm](assets/metrics/)

## Quy trình thực nghiệm

![Quy trình xử lý luồng mạng, phân loại và phát cảnh báo](assets/figures/fig_architecture.png)

1. Loại các bản ghi trùng lặp và xếp các luồng có cùng giá trị ở cả 42 đặc trưng vào cùng một nhóm khi chia tập.
2. Huấn luyện từng mô hình ở hai cấu hình, gồm cấu hình gốc và cấu hình có trọng số lớp. Mỗi cấu hình chạy năm lần.
3. Dùng tập xác thực để hiệu chuẩn xác suất và chọn ngưỡng cảnh báo cho từng lần chạy.
4. Đánh giá cả ba mô hình trên cùng 55.945 bản ghi kiểm tra. Một thí nghiệm riêng trên TON_IoT khảo sát mức độ thay đổi của kết quả khi huấn luyện lại trên bộ dữ liệu khác.

## Kết quả trên UNSW-NB15

**Macro-F1** là trung bình cộng điểm F1 của mười lớp. **FAR** là tỷ lệ luồng bình thường bị cảnh báo nhầm. Bảng dưới đây trình bày kết quả trung bình của năm lần chạy.

| Mô hình | Macro-F1 gốc | Macro-F1 có trọng số | FAR gốc | FAR có trọng số |
|---|---:|---:|---:|---:|
| Logistic Regression | 0,406 | 0,376 | 27,7% | 33,1% |
| Random Forest | 0,480 | 0,531 | 25,0% | 25,7% |
| XGBoost | 0,538 | 0,567 | 22,7% | 25,6% |

XGBoost đạt macro-F1 cao nhất ở cả hai cấu hình. Khi áp dụng trọng số lớp, tỷ lệ nhận diện đúng trung bình của bốn nhóm Analysis, Backdoor, Shellcode và Worms tăng từ 35,6% lên 66,7%. Với mức FAR trong bảng, cứ 1.000 luồng bình thường thì mô hình có trọng số phát thêm khoảng 29 cảnh báo nhầm.

Xem [Bảng 11 về phân loại đa lớp](assets/tables/bang_11.csv), [Bảng 17 về các lớp ít mẫu](assets/tables/bang_17.csv) và [Bảng 19 về hiệu quả cảnh báo](assets/tables/bang_19.csv).

## Cài đặt và chạy thử

Các lệnh dưới đây dùng PowerShell trên Windows với Git và Python 3.11 bản 64 bit. Có thể chạy bằng CPU.

### 1. Tạo môi trường

~~~powershell
git clone https://github.com/Hoang204-HHH/DT017_NIDS_UNSW-NB15.git
Set-Location DT017_NIDS_UNSW-NB15
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-lock.txt
$env:PYTHONPATH = "src"
$env:PYTHONUTF8 = "1"
~~~

### 2. Chuẩn bị dữ liệu và huấn luyện XGBoost

~~~powershell
& $py scripts/download_data.py
& $py -m nids.experiment --models xgb --variants base --seeds 11
~~~

Lần chạy này tạo mô hình XGBoost gốc với seed 11. Chương trình lưu mô hình trong `results/raw/xgb-base-s11/` để dùng cho các lần dự đoán tiếp theo.

### 3. Dự đoán trên 15 luồng mạng

~~~powershell
& $py -m nids.demo --model xgb --n 15 --seed 0
~~~

Tham số `--seed 0` cố định cách chọn 15 dòng minh họa từ tệp kiểm tra. Khi mở cửa sổ PowerShell mới, hãy chạy lại ba dòng khai báo `$py`, `$env:PYTHONPATH` và `$env:PYTHONUTF8` trong thư mục dự án.

## Cách đọc kết quả dự đoán

Cột `du_doan` ghi lớp có xác suất cao nhất. Cột `p_attack` ghi tổng xác suất của chín họ tấn công, bằng `1 - P(Normal)`. Chương trình phát cảnh báo khi giá trị này đạt hoặc vượt ngưỡng đã chọn trên tập xác thực.

Ba dòng trích từ [Bảng 28](assets/tables/bang_28.csv) minh họa kết quả của XGBoost với ngưỡng xấp xỉ 0,536.

| Dòng | Nhãn thật | Dự đoán | Xác suất tấn công | Cảnh báo |
|---:|---|---|---:|---|
| 75179 | Normal | Normal | 0,002 | Không |
| 56735 | Backdoor | Fuzzers | 0,999 | Có |
| 73423 | Normal | Fuzzers | 0,970 | Có |

Ở dòng 56735, hệ thống phát hiện được luồng tấn công nhưng nhận diện sai họ tấn công. Dòng 73423 là một cảnh báo giả vì luồng thực tế thuộc lớp Normal. Hai trường hợp này cho thấy vì sao đồ án đánh giá riêng khả năng phân loại và khả năng cảnh báo.

## Chạy lại các thí nghiệm

Để chạy kiểm thử và xem trước thứ tự các bước, dùng hai lệnh sau.

~~~powershell
& $py -m pytest -q
& $py scripts/run_all.py --dry-run
~~~

Để chạy trọn bộ thí nghiệm, bao gồm các mô hình đối chứng, thử nghiệm trên TON_IoT và phần tổng hợp kết quả, dùng lệnh dưới đây. Quá trình này có thể mất vài giờ tùy cấu hình máy.

~~~powershell
& $py scripts/run_all.py
~~~

Chương trình ghi bảng mới vào `results/tables/` và biểu đồ vào `results/figures/`. Thư mục [assets](assets/) giữ các kết quả đã dùng trong báo cáo để tiện so sánh.

## Cấu trúc dự án

| Đường dẫn | Nội dung |
|---|---|
| [configs/default.yaml](configs/default.yaml) | Cấu hình mô hình, cách chia tập và tham số thí nghiệm |
| [src/nids/](src/nids/) | Tiền xử lý, huấn luyện, hiệu chuẩn, đánh giá và dự đoán |
| [scripts/](scripts/) | Chuẩn bị dữ liệu và chạy các bước thực nghiệm |
| [tests/](tests/) | Kiểm thử các mô-đun và quy trình xử lý |
| [assets/index.csv](assets/index.csv) | Danh mục hình và bảng theo số thứ tự trong báo cáo |
