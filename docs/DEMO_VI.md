# Chạy ứng dụng phân đoạn MRI BraTS2020

## Xem nhanh kết quả đã xuất

Ứng dụng có thêm chế độ **Xem kết quả có sẵn**: chọn bệnh nhân để mở MRI/mask, không cần trọng số hoặc GPU. Xem [hướng dẫn riêng](SAVED_RESULTS_VI.md) về danh sách 56 ca test, bộ nhớ đệm, mở ZIP/thư mục và trạng thái 125 ca không nhãn. Các bước bên dưới dành cho **Chạy MRI mới**.

Ứng dụng dùng M6 Swin UNETR epoch 20 đã huấn luyện. Không cần huấn luyện lại. Cần ba thành phần: **mã ứng dụng**, **trọng số `best.pt`** và **bốn MRI NIfTI của cùng một bệnh nhân**.

## 1. Lấy mã và cài môi trường

Bản demo nằm trên nhánh **main**. Trên Windows, mở PowerShell ở thư mục muốn lưu dự án:

```powershell
git clone https://github.com/tthanh81/brats2020-segmentation.git
cd brats2020-segmentation
```

Mọi lệnh tiếp theo chạy trong thư mục này, nơi có `app.py` và `brats.py`.

Với máy mới, dùng Python 3.12 hoặc 3.13. Ví dụ cài bản chạy CPU:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-demo.txt
```

Với NVIDIA GPU, thay lệnh cài PyTorch CPU bằng lệnh CUDA phù hợp từ [hướng dẫn chính thức](https://pytorch.org/get-started/locally/). MONAI được cố định ở 1.6.1. Mỗi lần mở PowerShell mới, chuyển vào thư mục dự án và kích hoạt lại `.venv`; không cài lại thư viện mỗi lần. Nếu PowerShell chặn script kích hoạt, có thể dùng trực tiếp `.\.venv\Scripts\python.exe` thay cho `python` trong các lệnh dưới đây.

## 2. Tải trọng số và chuẩn bị MRI

### Bước 1: Tải trọng số M6 từ GitHub

```powershell
python scripts/prepare_demo.py --checkpoint-only
```

Lệnh tải từ [GitHub Releases - M6 demo v1](https://github.com/tthanh81/brats2020-segmentation/releases/tag/m6-demo-v1), kiểm tra SHA256 và đặt đúng vị trí:

```text
checkpoints/m6_epoch20/best.pt
```

Không cần tài khoản Kaggle để tải trọng số. Có thể [tải thủ công best.pt](https://github.com/tthanh81/brats2020-segmentation/releases/download/m6-demo-v1/best.pt), tạo thư mục `checkpoints/m6_epoch20` trong dự án rồi chép tệp vào đó. Tệp gốc có kích thước **196.204.401 byte**, được cung cấp qua Release để không đưa tệp lớn vào lịch sử Git.

SHA256 là mã kiểm tra tệp, **không phải lệnh cần nhập**:

```text
02a2930122c3994fa72342921c719f1f001d540f4fb2e106fe293607ed527421
```

### Bước 2: Chuẩn bị bốn MRI

Để tải hai ca mẫu từ [bản BraTS2020 gốc trên Kaggle](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation):

```powershell
python scripts/prepare_demo.py
```

Hoặc dùng `python scripts/prepare_demo.py --include-checkpoint` để tải cả MRI mẫu và trọng số. Việc truy cập dữ liệu MRI tuân theo quyền và điều kiện của bản phân phối BraTS/Kaggle; nếu dịch vụ yêu cầu xác thực, xem [hướng dẫn KaggleHub](https://github.com/Kaggle/kagglehub#authenticate). Không đưa khóa API vào mã nguồn hay Git.

| Thư mục sau khi tải | Vai trò | Ground truth |
|---|---|---|
| `data/demo/BraTS20_Training_002` | Ca thuộc 55 ca validation nội bộ | Có `*_seg.nii` |
| `data/demo/BraTS20_Validation_001` | Ca validation chính thức | Không có |

Có thể dùng MRI sẵn có thay cho hai ca mẫu. Một thư mục chỉ chứa một bệnh nhân, với bốn hậu tố `_t1.nii`, `_t1ce.nii`, `_t2.nii`, `_flair.nii`; cũng nhận `.nii.gz`. `_seg.nii` là tùy chọn, chỉ dùng đối chiếu sau dự đoán. App kiểm tra đủ kênh, cùng mã bệnh nhân, shape/affine khớp, voxel 1 mm và dữ liệu hữu hạn. Đầu vào là MRI BraTS đã đồng đăng ký/loại sọ; app không tự xử lý MRI lâm sàng thô và không nhận JPG/PNG thay cho bốn volume.

## 3. Kiểm tra và chạy giao diện

Chạy lệnh kiểm tra trước:

```powershell
python brats.py verify --checkpoint checkpoints/m6_epoch20/best.pt
```

Kết quả phải có `"status": "PASS"` và `"strict_load": true`. Nếu thiếu tệp, quay lại bước tải trọng số; nếu sai SHA256, lấy lại đúng tệp từ Release. Sau đó khởi động app:

```powershell
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Trên Windows cũng có thể chạy `start_demo.bat`. Giữ cửa sổ PowerShell đang chạy, mở địa chỉ **Local URL** mà Streamlit in ra trong trình duyệt. Đây là ứng dụng chạy trên máy khởi động Python, không phải một website đã triển khai công khai.

Chọn thư mục ca mẫu hoặc tải lên bốn NIfTI (và tùy chọn nhãn). Chọn “Chạy phân đoạn”, chờ xử lý. Giao diện hiển thị đồng thời T1, T1ce, T2 và FLAIR trên cùng một lát cắt; phía dưới là dự đoán và ground truth nếu có, chồng màu trên nền FLAIR. Một thanh trượt điều khiển đồng bộ tất cả các hình. Chuyển trục hoặc lát cắt chỉ vẽ lại kết quả đã lưu, không suy luận lại. Thay đầu vào sẽ xóa kết quả cũ để tránh trình bày nhầm.

Nếu có nhãn, Dice được tính trên toàn bộ volume 3D. Nếu không có nhãn, giao diện không tính Dice và không gọi dự đoán là ground truth. Có thể tải ZIP gồm `prediction.nii.gz`, `summary.json`, `comparison.png`.

Mask xuất ra giữ nguyên kích thước và affine MRI, dùng nhãn BraTS gốc 0/1/2/4. Nội bộ mô hình dùng 0/1/2/3. Quy ước Dice: cả hai mask rỗng = 1; chỉ một mask rỗng = 0.

## 4. Chạy một ca bằng dòng lệnh

```powershell
python brats.py predict --case-dir data/demo/BraTS20_Training_002 --checkpoint checkpoints/m6_epoch20/best.pt --out outputs/demo_labelled --device auto
python brats.py predict --case-dir data/demo/BraTS20_Validation_001 --checkpoint checkpoints/m6_epoch20/best.pt --out outputs/demo_unlabelled --device auto
```

`--out` phải là thư mục mới để không ghi đè. Thêm `--without-label` để không đọc mask của ca có nhãn. Mỗi `summary.json` ghi hash checkpoint, hash đầu vào, môi trường và thời gian suy luận. Nhãn không bao giờ đi vào model.

Giữ ROI 96³, overlap 0.25, Gaussian blending, batch suy luận 1 và ghép đầu ra trên CPU như mã đánh giá lịch sử. Không tự thêm hậu xử lý, đổi threshold hoặc hiệu chỉnh mô hình từ kết quả demo.

## 5. Mã train / validation / test

`brats.py train` là wrapper mới của các module, không phải mã đã sinh ra số liệu lịch sử. Source của tám notebook lịch sử đã được cung cấp trong [archive tại Release](https://github.com/tthanh81/brats2020-segmentation/releases/download/m6-demo-v1/historical_notebooks_sources.zip), giữ nội dung từng cell và bỏ output/metadata; manifest ghi hash gốc và bản công khai. Không dùng “Run All” trên notebook lịch sử chỉ để chuẩn bị demo: có cell train, tạo Dataset hoặc test.

Ví dụ tạo một lần chạy M1 MỚI (chỉ chạy khi thực sự muốn huấn luyện):

```powershell
python brats.py train --model M1 --data-root PATH_TO_BRATS --out outputs/new_m1 --device cuda:0
```

M1 và M6 bắt đầu từ đầu. M2/M3/M4a/M4b/M5 yêu cầu checkpoint M1 epoch 10 và SHA256 đã xác minh; nạp cả model, optimizer và scaler. M3/M5 dùng cosine LR với `T_max=10`, `eta_min=1e-6`; M4a/M5 dùng loss tổ hợp; M4b dùng sampling cân bằng lớp; M2 dùng augmentation. Bản mới lưu `epoch10.pt` của M1 để có điểm bắt đầu cho các nhánh. Các thay đổi về DataLoader/runtime có thể làm kết quả khác lịch sử.

```powershell
python brats.py train --model M3 --data-root PATH_TO_BRATS --init-checkpoint outputs/new_m1/epoch10.pt --init-sha256 VERIFIED_SHA256 --out outputs/new_m3 --device cuda:0
```

Chỉ resume các run do CLI mới tạo bằng `--resume` cùng cấu hình/budget. Mỗi epoch lưu `latest.pt`, lưu `best.pt` khi validation cải thiện và CSV history. Test không chạy tự động:

```powershell
python brats.py evaluate --checkpoint outputs/new_m1/best.pt --data-root PATH_TO_BRATS --split internal_validation --out outputs/new_m1_validation --device cuda:0
```

Đánh giá `--split test` đòi hỏi thêm `--allow-test` và checkpoint đã chọn trước theo validation. Không cần chạy lại 56 ca test của M6 cho demo hoặc cho báo cáo. Nếu cần dùng checkpoint M6 lịch sử với lệnh evaluate thì thêm `--frozen-m6`.

## 6. Biểu đồ báo cáo

```powershell
python brats.py plot --m6-history results/demo_verification/m6_training_history.csv --out outputs/my_report_figures
```

Lệnh chỉ đọc CSV, không dùng GPU hay inference. M6 chỉ có validation ở epoch 15 và 20; đường nét đứt nối các mốc đã đo, không phải kết quả ở những epoch khác. Bảng bảy cấu hình trong Git là bản tổng hợp chép từ output đã xác minh; provenance được giữ rõ trong README kết quả.

## 7. Chuẩn bị buổi trình bày

- Tải sẵn checkpoint và hai ca mẫu, cài thư viện trước; lúc demo có thể chạy ngoại tuyến.
- Nạp mô hình trước khi trình bày để tránh thời gian khởi động.
- CPU đã chạy thành công nhưng một volume mất khoảng 1,5–2,2 phút trong môi trường kiểm tra; cần đo lại trên máy thực tế.
- Có ảnh và mask dự phòng được ghi rõ là kết quả đã tính trước. Khi chạy trực tiếp, chọn ca và bấm nút để mô hình thực sự xử lý.
- Không đổi mô hình hoặc tham số dựa trên dữ liệu test. Chỉ minh họa kết quả, không dùng để kết luận chẩn đoán.
