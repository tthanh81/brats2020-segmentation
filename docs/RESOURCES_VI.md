# Bản đồ tài nguyên dự án

Điểm bắt đầu: [README](../README.md) và [hướng dẫn chạy demo](DEMO_VI.md). Mã demo hiện nằm trên **main**.

| Cần tìm | Vị trí | Cách sử dụng |
|---|---|---|
| Cài đặt, trọng số, MRI mẫu, mở app | [DEMO_VI.md](DEMO_VI.md) | Làm lần lượt các bước; không cần train lại |
| Trọng số M6 epoch 20 | [Release M6 demo v1](https://github.com/tthanh81/brats2020-segmentation/releases/tag/m6-demo-v1) | Tệp `best.pt` và `SHA256SUMS.txt`, tải công khai |
| Tự động tải trọng số | [prepare_demo.py](../scripts/prepare_demo.py) | `python scripts/prepare_demo.py --checkpoint-only` |
| Bốn MRI của hai ca mẫu | [Nguồn BraTS2020/Kaggle](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation) | `python scripts/prepare_demo.py`; dữ liệu theo điều kiện của nguồn phân phối |
| Chia train/validation/test | [split_manifest_seed42.csv](../splits/split_manifest_seed42.csv) | 257/55/56 bệnh nhân; test nội bộ khác test chính thức BraTS |
| Cấu hình và mô hình | [configs](../configs/), [src/models](../src/models/), [runner.py](../src/training/runner.py) | M1/M6 là hai mô hình chính; M2–M5 là cấu hình khảo sát |
| Đọc ảnh, chuẩn hóa, lấy patch | [src/data](../src/data/), [case.py](../src/inference/case.py) | Kiểm tra hình học, chuẩn hóa riêng mô thức, ghép kênh |
| Suy luận và xuất mask | [predict.py](../src/inference/predict.py), [brats.py](../brats.py) | ROI 96³, overlap 0,25, Gaussian blending, nhãn xuất 0/1/2/4 |
| Giao diện minh họa | [app.py](../app.py) | Bốn NIfTI cùng bệnh nhân; Ground truth tùy chọn |
| Xem kết quả đã xuất | [SAVED_RESULTS_VI.md](SAVED_RESULTS_VI.md), [danh mục](../resources/saved_results.json) | Chọn một trong 56 ca test; tải từng ca, không suy luận lại; 125 ca không nhãn đang chờ gói kết quả |
| Kết quả validation M1–M6 | [Bảng tổng hợp](../results/m1_m6_summary/validation_seven_model_means_summary.csv) | Bản chép từ output đã xác minh, không phải tệp xuất nguyên byte |
| Kết quả test gốc M6 | [JSON tổng hợp](../results/m1_m6_summary/m6_final_test_public_summary.json) | Mean Dice 0,8014070769174865, trên 56 ca nội bộ |
| Lịch sử huấn luyện M6 | [CSV](../results/demo_verification/m6_training_history.csv) | Bản sao theo byte; validation chỉ có epoch 15 và 20 |
| Nguồn thực thi lịch sử | [Archive notebook tại Release](https://github.com/tthanh81/brats2020-segmentation/releases/download/m6-demo-v1/historical_notebooks_sources.zip) | 8 notebook, giữ source từng cell, bỏ output/metadata; có manifest hash gốc và bản công khai |
| Hồ sơ kiểm tra demo | [results/demo_verification](../results/demo_verification/) | Phân biệt kiểm tra cũ và lần kiểm tra tích hợp mới |
| 56 gói dự đoán và ảnh xem nhanh | [Google Drive](https://drive.google.com/drive/folders/1ajj7O_UddBLbOVFSyPiN2nyzvHU6a0GS) | Kết quả suy luận lại để lưu mask; không trộn với số liệu test gốc |
| Notebook huấn luyện M6 trên Kaggle | [11-swin-unetr-training](https://www.kaggle.com/code/tthanhh811/11-swin-unetr-training) | Nguồn lịch sử; archive code công khai ở Release |
| Notebook xuất 56 mask | [12-m6-heldout-56-prediction-export](https://www.kaggle.com/code/tthanhh811/12-m6-heldout-56-prediction-export) | Xuất sản phẩm bằng mô hình đã cố định |

## Phân biệt các nhóm tệp

- `notebooks/06–11` là các bản tổng hợp để đọc. Archive ở Release là bản source thu hồi từ các notebook lịch sử, đã bỏ output và metadata. Hash tệp công khai khác hash tệp gốc; manifest ghi cả hai để đối chiếu, không gọi chúng là bản sao nguyên byte.
- `results/metrics/` và `results/extended_20epochs/` chứa kết quả lịch sử của baseline. Không lấy chúng làm kết quả M6. Số liệu M6 được chỉ rõ trong bảng trên.
- Trọng số M6 tải công khai từ GitHub Releases. Các bản sao Kaggle riêng tư còn được giữ để lưu trữ, nhưng không cần quyền truy cập chúng để chạy demo M6.
- MRI lấy từ nguồn BraTS/Kaggle; repository cung cấp đường dẫn và script tải. Không phân phối lại toàn bộ MRI trong Git.
- Việc công khai mã và trọng số không đồng nghĩa đã chạy lại độc lập toàn bộ bảy thực nghiệm. Không dùng `Run All` notebook lịch sử chỉ để mở demo; có cell huấn luyện, đánh giá và xuất dữ liệu.

## Kiểm tra tích hợp ngày 07/12/2026

Trước khi merge, bộ 18 kiểm tra demo và tải trọng số đã đạt trên CPU; công cụ kiểm tra giao thức xác nhận các tập 257/55/56 và cấu hình thực nghiệm. Trọng số gốc được đối chiếu SHA256 trước khi phát hành. Không huấn luyện lại, không chọn lại mô hình và không đánh giá lại 56 ca test để thực hiện lần tích hợp này.
