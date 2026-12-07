# Phân đoạn u não trên BraTS2020 bằng 3D U-Net và Swin UNETR

## Chạy ứng dụng minh họa M6

Ứng dụng có hai chế độ: **Xem kết quả có sẵn** (không cần GPU/trọng số) và **Chạy MRI mới**. Danh sách gồm 56 gói test đã xuất; chỉ tải bệnh nhân được chọn và lưu đệm. 125 ca validation chính thức được ghi rõ **chưa có gói dự đoán** trong danh sách hiện tại, không được coi là đã suy luận. Xem [hướng dẫn xem kết quả](docs/SAVED_RESULTS_VI.md).

Bản demo đã được tích hợp vào **nhánh `main`**. Điểm bắt đầu là [hướng dẫn chạy từng bước](docs/DEMO_VI.md) và [bản đồ tài nguyên dự án](docs/RESOURCES_VI.md).

- `app.py`: giao diện Streamlit nhận bốn MRI NIfTI, hiển thị dự đoán và Ground truth nếu có.
- `brats.py`: kiểm tra trọng số, suy luận một ca, và các lệnh huấn luyện/đánh giá chủ động.
- Tải **[trọng số M6 epoch 20](https://github.com/tthanh81/brats2020-segmentation/releases/tag/m6-demo-v1)** bằng `python scripts/prepare_demo.py --checkpoint-only`; không cần quyền Kaggle riêng tư để lấy trọng số. Mã nạp kiểm tra SHA256.
- Mã CLI được đóng gói sau thực nghiệm. Các lệnh huấn luyện không phải bản thực thi lịch sử đã sinh mọi số liệu trong báo cáo.


**Mã nguồn nghiên cứu và kết quả thực nghiệm** cho bài toán phân đoạn u não trên ảnh MRI 3D đa mô thức bằng PyTorch và MONAI. Dự án bắt đầu từ mô hình cơ sở 3D U-Net, sau đó mở rộng thành bảy cấu hình được đánh giá: M1, M2, M3, M4a, M4b, M5 và M6. Các phép so sánh dưới đây sử dụng một tập validation **nội bộ** cố định; chỉ M6 được chọn để đánh giá test cuối cùng trong quy trình so sánh hiện tại.

> **Tình trạng công bố mã nguồn (tháng 11/2026):** Các thực nghiệm M1–M6 và phần so sánh trên validation nội bộ đã hoàn tất. Checkpoint **M6 đã cố định** được đánh giá trên đủ 56 bệnh nhân thuộc tập test nội bộ. Các notebook 06–11 mới bổ sung là **bản tổng hợp để đọc và đối chiếu**, chưa phải notebook có thể chạy toàn bộ quy trình huấn luyện từ đầu đến cuối. Source của tám notebook lịch sử có bản công khai đã bỏ output/metadata trong [Release M6 demo v1](https://github.com/tthanh81/brats2020-segmentation/releases/tag/m6-demo-v1); toàn bộ quy trình M1–M6 **chưa được tái lập độc lập chỉ từ nhánh GitHub đã tái cấu trúc này**.
>
> **Lưu ý về tập test:** Các ca test nội bộ được tách từ tập huấn luyện có nhãn của BraTS2020, không phải tập test chính thức của cuộc thi BraTS. Repository đã có kết quả test lịch sử của các thực nghiệm trước. Vì vậy, **không được mô tả tập test này là chưa từng được truy cập trong toàn bộ lịch sử dự án**.

## 1. Thiết kế thực nghiệm

| Thành phần | Thiết lập |
|---|---|
| Dữ liệu | Các bệnh nhân thuộc tập huấn luyện có nhãn BraTS2020; nguồn Kaggle: `awsaf49/brats20-dataset-training-validation` |
| Phân chia dữ liệu | Seed cố định 42: **257 train / 55 validation / 56 test nội bộ** |
| MRI đầu vào | T1, T1ce, T2, FLAIR |
| Nhãn | Nền, NCR/NET, ED, ET; chuyển nhãn gốc `4` thành `3` |
| Patch huấn luyện | `96 × 96 × 96`, batch size bằng 1 |
| Suy luận và đánh giá | Suy luận bằng cửa sổ trượt trên toàn bộ volume; ROI `96 × 96 × 96`, tỷ lệ chồng lấp `0.25` |
| Chỉ số theo vùng | Dice cho WT (toàn bộ vùng u), TC (lõi u), ET (vùng u tăng quang) |
| Chọn checkpoint | Chỉ dựa trên validation nội bộ; checkpoint M6 epoch 20 được cố định trước lần test của quy trình hiện tại |

Các cấu hình M2–M5 tiếp tục huấn luyện 3D U-Net từ checkpoint M1 tại epoch 10 đến epoch 20. M6 được khởi tạo **từ đầu** và huấn luyện trong 20 epoch. Vì vậy, cùng số epoch không đồng nghĩa với cùng chi phí tính toán. Xem hồ sơ thực nghiệm và [tổng quan nghiên cứu](docs/M1_M6_RESEARCH_OVERVIEW.md) để biết các điều kiện và giới hạn chi tiết.

## 2. Kết quả validation nội bộ của bảy cấu hình

Các giá trị dưới đây là trung bình trên **cùng 55 bệnh nhân validation nội bộ**, sử dụng các checkpoint epoch 20 được báo cáo.

| Mô hình | Thay đổi chính | WT | TC | ET | Mean Dice |
|---|---|---:|---:|---:|---:|
| M1 | Mô hình cơ sở 3D U-Net, 20 epoch | 0.861699 | 0.743321 | 0.667613 | 0.757544 |
| M2 | Tăng cường dữ liệu 3D | 0.827139 | 0.727427 | 0.660358 | 0.738308 |
| M3 | Điều chỉnh tốc độ học theo hàm cosine | 0.865705 | 0.753051 | 0.671339 | 0.763365 |
| M4a | Dice + cross-entropy có trọng số + focal loss | 0.862155 | 0.743206 | 0.682176 | 0.762512 |
| M4b | Lấy mẫu patch cân bằng theo lớp | 0.857675 | 0.733379 | 0.661771 | 0.750942 |
| M5 | Kết hợp lịch tốc độ học và hàm mất mát tổ hợp | 0.868797 | 0.752799 | 0.678467 | 0.766687 |
| **M6** | **Swin UNETR, 15.705.646 tham số** | **0.870206** | **0.760337** | **0.697429** | **0.775991** |

**M6** được chọn theo tiêu chí Mean Dice trên validation đã xác định trước. Phân tích ghép cặp theo bệnh nhân bao gồm kiểm định Wilcoxon và hiệu chỉnh Holm. Cần diễn giải ý nghĩa thống kê và độ bất định dựa trên các tệp phân tích gốc đã xác minh, không suy ra chỉ từ bảng trung bình này.

- [CSV tổng hợp kết quả validation](results/m1_m6_summary/validation_seven_model_means_summary.csv)
- [Nguồn gốc dữ liệu tổng hợp](results/m1_m6_summary/README.md)

Các tệp CSV/JSON tổng hợp trong repository được **chép lại từ output Kaggle đã xác minh trước đó**, **không phải bản xuất giống từng byte** của các tệp kết quả nguồn.

## 3. Đánh giá test cuối cùng của M6 đã cố định

Checkpoint **Swin UNETR tại epoch 20** đã chọn được đánh giá một lần trên 56 bệnh nhân test nội bộ. Không lựa chọn lại mô hình, huấn luyện thêm hoặc tinh chỉnh siêu tham số dựa trên kết quả test.

| Vùng đánh giá | Dice | Khoảng tin cậy bootstrap 95% theo bệnh nhân |
|---|---:|---:|
| WT | 0.871992 | [0.849028, 0.892578] |
| TC | 0.808354 | [0.757233, 0.852442] |
| ET | 0.723875 | [0.648604, 0.790752] |
| **Mean Dice** | **0.801407** | **[0.762350, 0.836853]** |

- Đã đánh giá **56/56 bệnh nhân**; có **4** bệnh nhân có mask ground truth của vùng ET rỗng.
- SHA256 của checkpoint đã cố định: `02a2930122c3994fa72342921c719f1f001d540f4fb2e106fe293607ed527421`.
- Bản sao lưu: `tthanhh811/brats2020-m6-finaltest-56cases-seed42` trên Kaggle; đây là Dataset riêng tư, cần quyền truy cập. Cả bốn phần kết quả, mỗi phần 14 bệnh nhân, và bốn tệp kết quả cuối cùng đều đã được kiểm tra SHA256.
- [Tổng hợp kết quả test để công khai](results/m1_m6_summary/m6_final_test_public_summary.json)

Các khoảng tin cậy trên biểu diễn độ bất định của **chỉ số trung bình theo bệnh nhân** theo quy trình bootstrap của nghiên cứu; chúng **không phải** khoảng dự đoán Dice cho 95% bệnh nhân riêng lẻ. Kết quả validation và test là các thống kê mô tả trên hai nhóm bệnh nhân khác nhau, không phải so sánh ghép cặp.

## 4. Hướng dẫn cấu trúc repository

| Đường dẫn | Nội dung |
|---|---|
| `notebooks/`, các notebook 01–05 | Notebook về mô hình cơ sở và pipeline ban đầu |
| `notebooks/`, các notebook 06–11 | Bản đã biên tập để đọc và đối chiếu thực nghiệm M2–M6 |
| `src/data/` | Đọc MRI, tăng cường dữ liệu và lấy mẫu patch |
| `src/models/` | 3D U-Net, hàm mất mát tổ hợp M4a và hàm tạo Swin UNETR |
| `src/training/` | Các hàm hỗ trợ huấn luyện hiện có |
| `src/evaluation/` | Các hàm đánh giá trên toàn bộ volume |
| `splits/` | Tệp phân chia dữ liệu cố định theo bệnh nhân |
| `results/metrics/` và `results/extended_20epochs/` | Kết quả lịch sử của mô hình cơ sở |
| `results/m1_m6_summary/` | Các bảng và tệp tổng hợp kết quả công khai |
| `tests/` | Kiểm tra nhanh bằng dữ liệu tổng hợp trên CPU |
| `docs/` | Tổng quan nghiên cứu và tài liệu lịch sử |
| `requirements.txt` | Thư viện dùng chung |
| `requirements-demo.txt`, `app.py`, `brats.py` | Môi trường demo và điểm chạy ứng dụng |
| `docs/DEMO_VI.md`, `docs/RESOURCES_VI.md` | Hướng dẫn thực hiện và bản đồ toàn bộ tài nguyên |

### Phạm vi có thể tái lập từ mã nguồn hiện có

- Pipeline cơ sở và các module trước đây được giữ trong lịch sử commit, bao gồm commit mã nguồn thực nghiệm đã cố định `79a95a08f11694278114a89348cf8303a1e39d67`, thuộc nhánh `experiment/unet3d-optimization`.
- Các module bổ sung cho M4a, M4b và Swin UNETR đã vượt qua **kiểm tra nhanh bằng dữ liệu tổng hợp trên CPU** với Python 3.13.15, PyTorch 2.11.0+cpu và MONAI 1.6.1. Những kiểm tra này xác nhận một số hành vi cụ thể: hình học của bộ lấy mẫu, bước lan truyền thuận/ngược của hàm mất mát và số tham số Swin UNETR; chúng **không xác nhận khả năng tái lập toàn bộ thực nghiệm**.
- Các notebook từ `06-...` đến `11-...` chủ yếu dùng để giải thích và đối chiếu. Những đường dẫn `original_notebooks/` hoặc `scripts/historical_cells/` được nhắc bên trong chúng thuộc **kho lưu trữ chuẩn bị nghiên cứu riêng**, không phải các thư mục đi kèm repository công khai này.
- Tám notebook thực thi lịch sử có bản source công khai tại Release; các bản gốc nguyên byte, tệp phân tích đầy đủ và trọng số huấn luyện khác còn được lưu trong bản sao dự án. Riêng M6 dùng demo tải công khai từ GitHub Releases. Người khác không mặc nhiên có quyền truy cập các Dataset Kaggle riêng tư. Vì vậy, chỉ riêng repository này hiện chưa tạo thành một bộ mã hoàn chỉnh để tái lập toàn bộ nghiên cứu từ đầu.

**Không dùng `Run All` trên các notebook đối chiếu để thử huấn luyện lại.** Việc cập nhật repository không yêu cầu đánh giá lại tập test cuối cùng gồm 56 bệnh nhân.

## 5. Checkpoint, dữ liệu và tính minh bạch của nghiên cứu

- Lịch sử Git không chứa checkpoint dung lượng lớn, MRI hoặc thông tin xác thực. **Trọng số M6 dùng demo được cung cấp qua [GitHub Releases](https://github.com/tthanh81/brats2020-segmentation/releases/tag/m6-demo-v1)**. Dữ liệu MRI tải từ nguồn BraTS/Kaggle; bộ 56 gói dự đoán có liên kết trong [bản đồ tài nguyên](docs/RESOURCES_VI.md).
- Mã định danh Kaggle Dataset và các bản ghi SHA256 được cung cấp khi có để truy xuất nguồn gốc và kiểm tra tính toàn vẹn. Dataset riêng tư yêu cầu quyền truy cập của chủ sở hữu.
- Kết quả trên 55 bệnh nhân validation được dùng để so sánh M1–M6 và chọn checkpoint trước khi cố định. **Không dùng kết quả test để thay đổi lựa chọn đó.**
- Commit mã nguồn thực nghiệm và commit tái cấu trúc sau đó có vai trò khác nhau: một bên ghi nhận nguồn thực thi lịch sử, bên còn lại tổ chức lại mã và tài liệu. Không trình bày các module mới như thể chúng đã được sử dụng nguyên trạng trong mọi lần huấn luyện trước đây.

## 6. Giới hạn và tài liệu liên quan

Đây là nghiên cứu so sánh nội bộ trên một cách chia dữ liệu cố định, chưa có đủ bằng chứng về khả năng tổng quát hóa trên dữ liệu bên ngoài. Các cấu hình cũng khác nhau về chi phí tính toán. Tập test đã từng được truy cập trong các bước thực nghiệm lịch sử khác của dự án. Không xem các kết quả này là bằng chứng về độ an toàn hoặc khả năng đáp ứng yêu cầu chẩn đoán lâm sàng.

Tài liệu bổ sung:

- [Tổng quan nghiên cứu M1–M6](docs/M1_M6_RESEARCH_OVERVIEW.md)
- [README mô hình cơ sở được lưu để tham khảo lịch sử](docs/README_LEGACY_BASELINE.md) — mô tả trạng thái trước đây của dự án; một số thông tin tiến độ trong đó đã được thay thế.

**Chỉ phục vụ nghiên cứu và học tập; không phải thiết bị y tế.**
