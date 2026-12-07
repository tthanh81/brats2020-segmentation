# Xem kết quả có sẵn

Chế độ này mở MRI và mask **đã tính trước**, không nạp checkpoint, không huấn luyện hoặc suy luận lại. Có thể đổi trục/lát cắt và xem đồng thời bốn MRI, dự đoán, Ground truth nếu có.

## Chạy ứng dụng

Từ thư mục repository, kích hoạt môi trường Python. Nếu chỉ xem kết quả, không cần cài PyTorch/MONAI:

```powershell
python -m pip install -r requirements-viewer.txt
python -m streamlit run app.py
```

Chọn **Xem kết quả có sẵn**. Muốn dự đoán MRI mới, chọn **Chạy MRI mới** và cài môi trường đầy đủ theo [DEMO_VI.md](DEMO_VI.md).

## Ba cách mở

1. **Danh sách có sẵn:** chọn bộ dữ liệu, mã bệnh nhân rồi bấm **Mở kết quả**. Chỉ gói được chọn mới tải từ Drive, lưu tại `outputs/saved_cache/`; lần mở sau dùng bản lưu. Cần Internet lần đầu và nguồn Drive cho phép tải. Nếu Drive yêu cầu quyền hoặc giới hạn lượt tải, dùng hai cách dưới; ứng dụng không tự đăng nhập hay thay quyền chia sẻ.
2. **Gói ZIP trên máy:** tải lên một gói bệnh nhân đã xuất đầy đủ. Không phải ZIP chỉ có `prediction.nii.gz`.
3. **Thư mục trên máy chủ:** đặt các ZIP tại một thư mục trên **máy chạy Streamlit**, nhập đường dẫn rồi chọn bệnh nhân. Không cần chọn lại bốn MRI riêng lẻ. Khi app chạy trên máy chủ dùng chung, người xem chỉ cần trình duyệt; gói nằm phía máy chủ.

## Dữ liệu hiện có

- **56 ca test nội bộ:** danh mục khớp đúng `splits/split_manifest_seed42.csv`. Các gói từ [Drive của nhóm](https://drive.google.com/drive/folders/1ajj7O_UddBLbOVFSyPiN2nyzvHU6a0GS) chứa bốn MRI, Ground truth, mask và `summary.json`. Điểm hiển thị lấy từ **lần xuất mask**, không thay thế lần test gốc trong báo cáo.
- **125 ca validation chính thức không nhãn:** hiện chưa có gói dự đoán trong danh mục. Nút mở từ danh sách bị khóa, không tạo kết quả giả. Nếu nhóm đã có sản phẩm suy luận, có thể mở ZIP/thư mục ngay; cập nhật `drive_file_id` và `size_bytes` của từng ca trong `resources/saved_results.json` để đưa lên danh sách. Chế độ xem không tự chạy cả 125 ca.
- Ca không có Ground truth **không hiển thị Dice**, kể cả khi `summary.json` còn trường điểm cũ. Không suy ra độ chính xác từ ảnh dự đoán đơn thuần.

## Định dạng gói

Mỗi ZIP chứa một thư mục bệnh nhân (hoặc các tệp ở gốc):

```text
BraTS20_Validation_001/
  BraTS20_Validation_001_t1.nii
  BraTS20_Validation_001_t1ce.nii
  BraTS20_Validation_001_t2.nii
  BraTS20_Validation_001_flair.nii
  prediction.nii.gz
  summary.json
  SHA256.json
```

Chấp nhận `.nii` hoặc `.nii.gz`. Ground truth mang hậu tố `_seg` nếu có. MRI và mask phải cùng kích thước/affine; mask dùng nhãn BraTS gốc 0/1/2/4. `summary.json` phải ghi đúng mã bệnh nhân và SHA256 trọng số M6 đã cố định. `SHA256.json`, nếu có, được kiểm tra trước khi hiển thị.

Để gộp MRI với **dự đoán đã xuất** từ CLI, không chạy lại mô hình:

```powershell
python scripts/package_saved_result.py --case-dir data/demo/BraTS20_Validation_001 --result-dir outputs/prediction_001 --out outputs/saved_packages/BraTS20_Validation_001.zip
```

Đóng gói không tạo dự đoán mới. `--result-dir` phải chứa `prediction.nii(.gz)` và `summary.json` do lần suy luận hiện có tạo ra. Mã nguồn không chứa MRI hoặc checkpoint lớn trong Git.

## Phạm vi triển khai

Chế độ xem chạy CPU và không tải trọng số. Một ca BraTS có bốn volume nên vẫn cần bộ nhớ để xem đầy đủ; ứng dụng chỉ giữ ca đang mở trong phiên. Triển khai lên máy chủ trực tuyến là bước riêng: thêm chức năng xem vào GitHub không tự tạo một URL app công khai, và không tự công khai bộ MRI/kết quả.
