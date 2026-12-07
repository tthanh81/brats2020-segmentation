"""Streamlit saved-result browser, usable without torch/checkpoint/GPU."""
import hashlib
import io
import json
from pathlib import Path

import streamlit as st

from src.inference.saved_results import read_catalog, cache_package, load_saved_package
from src.inference.visualize import multimodal_figure, slice_figure


@st.fragment
def render_saved_result():
    case, prediction, summary = st.session_state['saved_result']
    st.success(f'{case.subject_id} - Kết quả đã tính trước')
    key = hashlib.sha256(st.session_state['saved_signature'].encode()).hexdigest()[:12]
    axis_name = st.selectbox('Mặt phẳng theo trục dữ liệu', ['Trục 2', 'Trục 1', 'Trục 0'], key=f'saved_axis_{key}')
    axis = int(axis_name[-1])
    areas = (prediction > 0).sum(axis=tuple(i for i in range(3) if i != axis))
    default = int(areas.argmax()) if areas.any() else prediction.shape[axis] // 2
    index = st.slider('Lát cắt', 0, prediction.shape[axis] - 1, default, key=f'saved_slice_{key}_{axis}')
    st.caption('Đổi mặt phẳng/lát cắt chỉ hiển thị lại MRI và mask đã lưu; không suy luận lại.')
    st.subheader('Bốn MRI - cùng một lát cắt')
    st.pyplot(multimodal_figure(case, axis, index))
    st.subheader('Dự đoán và Ground truth trên FLAIR' if case.target is not None else 'Dự đoán trên FLAIR')
    st.pyplot(slice_figure(case, prediction, axis, index, modality=3, show_mri=False))
    st.caption('NCR/NET: đỏ · ED: xanh · ET: vàng. Hiển thị theo trục voxel. Dự đoán không phải Ground truth.')
    scores = summary.get('dice')
    if case.target is not None and isinstance(scores, dict) and all(k in scores for k in ('WT','TC','ET','mean_dice')):
        for col, name in zip(st.columns(4), ['WT','TC','ET','mean_dice']):
            col.metric(name, f'{scores[name]:.4f}')
        st.caption('Dice toàn thể tích được lưu trong lần xuất mask; có thể sai khác nhỏ với lần test gốc trong báo cáo.')
    elif case.target is None:
        st.info('Không có Ground truth: chỉ xem dự đoán, không báo cáo Dice.')
    else:
        st.info('Gói có Ground truth nhưng chưa lưu Dice; chế độ xem không tính lại chỉ số.')
    st.download_button('Tải thông tin kết quả', json.dumps(summary, ensure_ascii=False, indent=2), file_name=f'{case.subject_id}_summary.json')


def saved_results_page():
    st.info('Chọn bệnh nhân để xem MRI và mask đã xuất. Không cần trọng số hoặc GPU; chỉ tải ca được chọn.')
    entries = read_catalog()
    with st.sidebar:
        group = st.selectbox('Bộ dữ liệu', ['56 ca test nội bộ', '125 ca validation chính thức không nhãn'])
        collection = 'test' if group.startswith('56') else 'official_validation'
        source = st.radio('Nguồn kết quả', ['Danh sách có sẵn', 'Gói ZIP trên máy', 'Thư mục trên máy chủ'])
    selected = None
    if source == 'Danh sách có sẵn':
        group_entries = [e for e in entries if e['collection'] == collection]
        selected = st.selectbox('Bệnh nhân', group_entries, format_func=lambda e: e['subject_id'])
        st.caption('Lần đầu cần Internet; gói đã tải được lưu đệm trên máy chạy app.')
        ready = bool(selected.get('drive_file_id'))
        if not ready:
            st.info('Chưa có gói dự đoán cho ca này trong danh sách. Có thể mở gói ZIP đã xuất hoặc thư mục kết quả của nhóm.')
        signature = f'catalog:{selected["subject_id"]}:{selected.get("drive_file_id", "pending")}'
        if selected.get('drive_file_id'):
            st.link_button('Mở gói gốc trên Drive', f'https://drive.google.com/file/d/{selected["drive_file_id"]}/view')
        payload = None
    elif source == 'Gói ZIP trên máy':
        uploaded = st.file_uploader('Gói có bốn MRI, prediction.nii(.gz), summary.json và Ground truth nếu có', type=['zip'])
        payload = uploaded.getvalue() if uploaded else None
        signature = 'upload:' + (hashlib.sha256(payload).hexdigest() if payload else '')
        ready = bool(payload)
    else:
        root = st.text_input('Thư mục chứa các gói ZIP trên máy chạy app', 'outputs/saved_packages')
        prefix = 'BraTS20_Training_' if collection == 'test' else 'BraTS20_Validation_'
        packages = sorted(Path(root).glob(prefix + '*.zip')) if root else []
        package = st.selectbox('Gói kết quả', packages, format_func=lambda p: p.name) if packages else None
        if not packages:
            st.info('Thư mục chưa có gói kết quả thuộc bộ dữ liệu đã chọn.')
        ready = package is not None
        signature = repr((str(package.resolve()), package.stat().st_size, package.stat().st_mtime_ns)) if ready else 'local:empty'
        payload = None
    if st.session_state.get('saved_signature') != signature:
        st.session_state.pop('saved_result', None)
        st.session_state['saved_signature'] = signature
    if st.button('Mở kết quả', type='primary', disabled=not ready):
        try:
            with st.spinner('Đang tải và kiểm tra gói kết quả…'):
                if source == 'Danh sách có sẵn':
                    archive = cache_package(selected)
                elif source == 'Gói ZIP trên máy':
                    archive = io.BytesIO(payload)
                else:
                    archive = package
                result = load_saved_package(archive, selected['subject_id'] if selected else None)
                if collection == 'official_validation' and not result[0].subject_id.startswith('BraTS20_Validation_'):
                    raise ValueError('Gói không thuộc validation chính thức.')
                if collection == 'official_validation' and result[0].target is not None:
                    raise ValueError('Danh mục validation chính thức này dành cho 125 ca không có Ground truth.')
                if collection == 'test' and result[0].subject_id not in {e['subject_id'] for e in entries if e['collection']=='test'}:
                    raise ValueError('Gói không thuộc danh sách 56 ca test nội bộ.')
                st.session_state['saved_result'] = result
        except Exception as exc:
            st.error(str(exc))
    if 'saved_result' in st.session_state:
        render_saved_result()
