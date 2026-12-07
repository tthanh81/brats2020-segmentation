"""Local Streamlit demonstration of the fixed M6 checkpoint."""
from pathlib import Path
import hashlib
import io
import tempfile
import time
import zipfile

import streamlit as st

from src.inference.visualize import slice_figure, multimodal_figure

st.set_page_config(page_title='Phân đoạn u não MRI', page_icon='🧠', layout='wide')
st.title('Phân đoạn u não trên MRI đa mô thức')
st.caption('Swin UNETR · BraTS2020 · T1 / T1ce / T2 / FLAIR')
mode = st.sidebar.radio('Chế độ', ['Xem kết quả có sẵn', 'Chạy MRI mới'])
if mode == 'Xem kết quả có sẵn':
    from src.saved_viewer import saved_results_page
    saved_results_page()
    st.stop()

st.info('Chọn đủ bốn volume NIfTI của cùng một bệnh nhân. Dùng MRI BraTS đã đồng đăng ký, loại sọ và đưa về độ phân giải 1 mm.')


@st.cache_resource(show_spinner=False)
def cached_model(path, fingerprint, device):
    from src.inference.predict import load_m6
    return load_m6(path, device)


with st.sidebar:
    st.header('Thiết lập demo')
    ckpt = st.text_input('Checkpoint M6', 'checkpoints/m6_epoch20/best.pt')
    device_name = st.selectbox('Thiết bị', ['auto', 'cpu', 'cuda:0'])
    source = st.radio('Nguồn dữ liệu', ['Thư mục trên máy', 'Tải các tệp NIfTI'])
    folder = st.text_input('Thư mục của một bệnh nhân', 'data/demo/BraTS20_Training_002') if source == 'Thư mục trên máy' else ''
    uploads = st.file_uploader('Chọn 4 MRI và tùy chọn *_seg.nii(.gz)', type=['nii', 'gz'], accept_multiple_files=True) if source != 'Thư mục trên máy' else []
    use_gt = st.checkbox('Đối chiếu nhãn tham chiếu nếu có', value=True)
    st.caption('Nhãn tham chiếu chỉ dùng đối chiếu sau dự đoán, không đưa vào mô hình.')

# Clear stale predictions when input/checkpoint/label options change.
if source == 'Thư mục trên máy':
    local_paths = sorted(Path(folder).glob('*.nii*')) if folder else []
    input_fingerprint = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in local_paths if p.is_file()]
else:
    input_fingerprint = [(u.name, hashlib.sha256(u.getvalue()).hexdigest()) for u in uploads]
ckpt_path = Path(ckpt)
ckpt_fingerprint = (str(ckpt_path.resolve()), ckpt_path.stat().st_size, ckpt_path.stat().st_mtime_ns) if ckpt_path.is_file() else (ckpt,)
signature = repr((source, input_fingerprint, ckpt_fingerprint, use_gt, device_name))
if st.session_state.get('input_signature') != signature:
    st.session_state.pop('result', None)
    st.session_state['input_signature'] = signature

if st.button('Chạy phân đoạn', type='primary'):
    try:
        from src.inference.case import load_case_folder
        from src.inference.predict import predict_case, save_prediction
        with tempfile.TemporaryDirectory(prefix='brats_upload_') as temp:
            case_folder = folder
            if source != 'Thư mục trên máy':
                names = [Path(u.name).name for u in uploads]
                if len(names) != len(set(names)):
                    raise ValueError('Có tên tệp trùng lặp.')
                for upload, name in zip(uploads, names):
                    if not (name.lower().endswith('.nii') or name.lower().endswith('.nii.gz')):
                        raise ValueError('Chỉ nhận .nii hoặc .nii.gz.')
                    (Path(temp) / name).write_bytes(upload.getvalue())
                case_folder = temp
            with st.spinner('Kiểm tra và chuẩn hóa MRI…'):
                case = load_case_folder(case_folder, include_target=use_gt)
            with st.spinner('Đang nạp mô hình và chạy dự đoán…'):
                model, device = cached_model(str(ckpt_path.resolve()), ckpt_fingerprint, device_name)
                prediction, seconds = predict_case(model, case, device)
            out = Path('outputs/demo') / f'{time.time_ns()}'
            out.parent.mkdir(parents=True, exist_ok=True)
            summary = save_prediction(case, prediction, out, seconds, device)
            fig = slice_figure(case, prediction)
            fig.savefig(out / 'comparison.png', dpi=180)
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
                for name in ('prediction.nii.gz', 'summary.json', 'comparison.png'):
                    archive.write(out / name, name)
            # The live view uses arrays retained in memory, not temporary paths.
            st.session_state['result'] = (case, prediction, summary, buffer.getvalue())
    except Exception as exc:
        st.error(str(exc))


@st.fragment
def render_result():
    """Slice controls redraw stored arrays without rerunning the inference block."""
    case, prediction, summary, zipped = st.session_state['result']
    st.success(f'Đã phân đoạn {case.subject_id} · {summary["inference_seconds"]:.1f} giây · {summary["device"]}')
    view_key = hashlib.sha256(st.session_state['input_signature'].encode()).hexdigest()[:16]
    axis_name = st.selectbox('Mặt phẳng theo trục dữ liệu', ['Trục 2', 'Trục 1', 'Trục 0'], key=f'view_axis_{view_key}')
    axis = int(axis_name[-1])
    areas = (prediction > 0).sum(dim=tuple(i for i in range(3) if i != axis))
    default_index = int(areas.argmax()) if bool(areas.any()) else case.reference.shape[axis] // 2
    index = st.slider('Lát cắt', 0, case.reference.shape[axis] - 1, default_index, key=f'view_slice_{view_key}_{axis}')
    st.caption('Chuyển trục hoặc lát cắt chỉ cập nhật hình từ kết quả đã lưu; không chạy lại mô hình.')
    st.subheader('Bốn MRI đầu vào — cùng một lát cắt')
    st.pyplot(multimodal_figure(case, axis, index))
    st.subheader('Kết quả phân đoạn trên nền FLAIR')
    st.pyplot(slice_figure(case, prediction, axis, index, modality=3, show_mri=False))
    st.caption('NCR/NET: đỏ · ED: xanh · ET: vàng. Ảnh hiển thị theo trục voxel, không dùng để kết luận định hướng giải phẫu.')
    if 'dice' in summary:
        cols = st.columns(4)
        for col, name in zip(cols, ['WT', 'TC', 'ET', 'mean_dice']):
            col.metric(name, f'{summary["dice"][name]:.4f}')
        st.caption('Dice được tính trên toàn bộ volume 3D, không chỉ lát cắt đang xem.')
    else:
        st.info('Ca này không dùng nhãn tham chiếu: hiển thị dự đoán, không tính Dice.')
    st.download_button('Tải mask, hình và thông tin kết quả', zipped, file_name=f'{case.subject_id}_prediction.zip', mime='application/zip')
    st.caption('Mask xuất ra dùng nhãn BraTS gốc 0, 1, 2, 4. Dự đoán không phải ground truth.')


if 'result' in st.session_state:
    render_result()
