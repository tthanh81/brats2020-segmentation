# Bộ code và demo BraTS2020

Bộ code gồm điểm chạy `brats.py`, giao diện `app.py`, các module dữ liệu/mô hình/huấn luyện/đánh giá và test. Demo sử dụng đúng M6 Swin UNETR epoch 20 đã được chọn trước lần test cuối. Không cần train lại để chạy demo.

## 1. Chuẩn bị môi trường

Dùng Python 3.12 hoặc 3.13, nên tạo môi trường riêng. Ví dụ trên Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-demo.txt
```

Nếu máy có GPU NVIDIA, cài bản PyTorch CUDA phù hợp thay cho bản CPU. Môi trường xác minh bản demo: Python 3.12.16, PyTorch 2.15.0+cpu, MONAI 1.6.1, einops 0.8.2. Lần huấn luyện lịch sử M6 sử dụng PyTorch 2.11.0+cu128, MONAI 1.6.1, Tesla T4. Không cam kết kết quả giống từng bit giữa CPU và CUDA/AMP.

## 2. Checkpoint và dữ liệu demo

Đặt checkpoint tại `checkpoints/m6_epoch20/best.pt`. Checkpoint không nằm trong Git. Nguồn: https://www.kaggle.com/datasets/tthanhh811/brats2020-m6-epoch20-seed42 (riêng tư, cần quyền chủ sở hữu).

SHA256 được kiểm tra trước khi nạp:

```text
02a2930122c3994fa72342921c719f1f001d540f4fb2e106fe293607ed527421
```

Hai ca mẫu:

| Thư mục | Vai trò | Nhãn tham chiếu |
|---|---|---|
| `data/demo/BraTS20_Training_002` | Một ca thuộc 55 ca validation nội bộ | Có `*_seg.nii` |
| `data/demo/BraTS20_Validation_001` | Một ca validation chính thức chưa có nhãn trong bản Kaggle | Không có |

Mỗi thư mục chứa cùng tiền tố bệnh nhân và bốn hậu tố `_t1.nii`, `_t1ce.nii`, `_t2.nii`, `_flair.nii`; cũng nhận `.nii.gz`. Chỉ một bệnh nhân trong mỗi thư mục. File `_seg.nii` là tùy chọn. Demo kiểm tra đủ kênh, cùng tiền tố, shape/affine khớp, voxel 1 mm và dữ liệu hữu hạn. MRI phải có sẵn các bước đồng đăng ký/loại sọ như BraTS; demo không tự xử lý MRI lâm sàng thô, không nhận JPG/PNG làm đầu vào mô hình.

Tải hai ca mẫu từ bộ BraTS công khai bằng client chính thức:

```powershell
python scripts/prepare_demo.py
```

Nếu đã xác thực Kaggle và có quyền truy cập checkpoint riêng tư:

```powershell
python scripts/prepare_demo.py --include-checkpoint
```

Hoặc giải nén gói tài nguyên riêng tư đi kèm vào thư mục repo để có sẵn checkpoint, hai ca mẫu, notebook gốc và kết quả chạy thử. Không đưa gói tài nguyên này lên repo công khai.

## 3. Kiểm tra và chạy giao diện

```powershell
python brats.py verify --checkpoint checkpoints/m6_epoch20/best.pt
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Trên Windows cũng có thể chạy `start_demo.bat`. Mở địa chỉ localhost mà Streamlit in ra. Đây là ứng dụng chạy trên máy khởi động Python, không phải một website đã triển khai công khai.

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

`brats.py train` là wrapper mới của các module, không phải mã đã sinh ra số liệu lịch sử. Lịch sử chính xác nằm trong tám notebook gốc Kaggle, được lưu riêng trong gói tài nguyên kèm manifest SHA256. Không dùng “Run All” trên notebook lịch sử chỉ để chuẩn bị demo: có cell train, tạo Dataset hoặc test.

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
