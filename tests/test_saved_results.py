import io
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest

from src.inference.saved_results import M6_SHA256, cache_package, load_saved_package, read_catalog


def make_package(tmp_path, sid='BraTS20_Validation_001', gt=False, pred_label=4, affine=None):
    folder = tmp_path / sid
    folder.mkdir(exist_ok=True)
    shape = (6, 7, 8)
    for key in ('t1','t1ce','t2','flair'):
        nib.save(nib.Nifti1Image(np.ones(shape, np.int16), np.eye(4)), folder/f'{sid}_{key}.nii')
    pred = np.zeros(shape, np.uint8)
    pred[2:4,2:4,2:4] = pred_label
    nib.save(nib.Nifti1Image(pred, np.eye(4) if affine is None else affine), folder/'prediction.nii.gz')
    if gt:
        nib.save(nib.Nifti1Image(pred, np.eye(4)), folder/f'{sid}_seg.nii')
    summary = {'subject_id':sid, 'checkpoint_sha256':M6_SHA256, 'ground_truth_available':True,
               'dice':{'WT':.9,'TC':.8,'ET':.7,'mean_dice':.8}}
    (folder/'summary.json').write_text(json.dumps(summary))
    archive = tmp_path/f'{sid}.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for f in folder.iterdir():
            z.write(f, f'{sid}/{f.name}')
    return archive


def test_saved_labels_and_arrays_survive_temporary_folder(tmp_path):
    archive = make_package(tmp_path, gt=True)
    case, pred, summary = load_saved_package(archive)
    assert case.image.shape == (4,6,7,8)
    assert pred[2,2,2] == case.target[2,2,2] == 3
    assert summary['dice']['mean_dice'] == .8
    assert case.reference.shape == pred.shape


def test_no_ground_truth_removes_stale_dice(tmp_path):
    case, _, summary = load_saved_package(make_package(tmp_path))
    assert case.target is None
    assert 'dice' not in summary
    assert summary['ground_truth_available'] is False


@pytest.mark.parametrize('label', [3, 9])
def test_invalid_original_labels_rejected(tmp_path, label):
    with pytest.raises(ValueError, match='nhãn gốc'):
        load_saved_package(make_package(tmp_path, pred_label=label))


def test_geometry_and_subject_mismatch_rejected(tmp_path):
    with pytest.raises(ValueError, match='affine'):
        load_saved_package(make_package(tmp_path, affine=np.diag([2,1,1,1])))
    with pytest.raises(ValueError, match='bệnh nhân đã chọn'):
        load_saved_package(make_package(tmp_path), expected_subject='BraTS20_Validation_002')


def test_path_traversal_rejected(tmp_path):
    archive = tmp_path/'bad.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('../escape', 'not allowed')
    with pytest.raises(ValueError, match='Đường dẫn'):
        load_saved_package(archive)
    assert not (tmp_path/'escape').exists()


def test_checksum_failure_rejected(tmp_path):
    archive = make_package(tmp_path)
    with zipfile.ZipFile(archive,'a') as z:
        z.writestr('BraTS20_Validation_001/SHA256.json', json.dumps({'summary.json':'0'*64}))
    with pytest.raises(ValueError, match='SHA256'):
        load_saved_package(archive)


def test_cache_downloads_only_once(tmp_path):
    content = make_package(tmp_path).read_bytes()
    calls = []
    def fake_download(**kwargs):
        calls.append(kwargs)
        Path(kwargs['output']).write_bytes(content)
    entry = {'subject_id':'BraTS20_Validation_001', 'drive_file_id':'abc123', 'size_bytes':len(content)}
    with patch('gdown.download', side_effect=fake_download):
        first = cache_package(entry,tmp_path/'cache')
        assert cache_package(entry,tmp_path/'cache') == first
    assert len(calls) == 1
    assert calls[0]['use_cookies'] is False


def test_catalog_covers_exact_test_split_and_pending_validation():
    import csv
    cases = read_catalog()
    split = Path(__file__).resolve().parents[1]/'splits/split_manifest_seed42.csv'
    expected = {r['subject_id'] for r in csv.DictReader(split.open()) if r['split']=='test'}
    test = [c for c in cases if c['collection']=='test']
    validation = [c for c in cases if c['collection']=='official_validation']
    assert len(test) == 56 and {c['subject_id'] for c in test} == expected
    assert all(c['drive_file_id'] for c in test)
    assert len(validation) == 125 and all(c['drive_file_id'] is None for c in validation)


def test_viewer_opens_package_and_redraws_without_model(tmp_path):
    from streamlit.testing.v1 import AppTest
    sid = 'BraTS20_Training_015'
    make_package(tmp_path,sid=sid,gt=True)
    at = AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    assert not at.exception
    assert at.sidebar.radio[0].value == 'Xem kết quả có sẵn'
    at.sidebar.radio[1].set_value('Thư mục trên máy chủ').run()
    at.text_input[0].set_value(str(tmp_path)).run()
    at.button[0].click().run()
    assert not at.exception and len(at.metric)==4
    # Repainting a slice must not try to reload an archive or import the model.
    with patch('src.saved_viewer.load_saved_package', side_effect=AssertionError('loaded twice')):
        at.slider[0].set_value(3).run()
        assert not at.exception
        next(s for s in at.selectbox if s.label=='Mặt phẳng theo trục dữ liệu').set_value('Trục 0').run()
        assert not at.exception and at.slider[0].max == 5
    at.sidebar.selectbox[0].set_value('125 ca validation chính thức không nhãn').run()
    assert not at.metric and not at.slider


def test_unlabelled_package_has_no_metrics_in_ui(tmp_path):
    from streamlit.testing.v1 import AppTest
    make_package(tmp_path)
    at = AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    at.sidebar.selectbox[0].set_value('125 ca validation chính thức không nhãn').run()
    assert at.button[0].disabled
    at.sidebar.radio[1].set_value('Thư mục trên máy chủ').run()
    at.text_input[0].set_value(str(tmp_path)).run()
    at.button[0].click().run()
    assert not at.exception and not at.metric and at.slider


def test_switch_to_new_mri_keeps_prediction_controls_without_loading_model():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    at.sidebar.radio[0].set_value('Chạy MRI mới').run()
    assert not at.exception
    assert any(b.label == 'Chạy phân đoạn' for b in at.button)
    assert any(t.label == 'Checkpoint M6' for t in at.text_input)


def test_package_command_preserves_existing_prediction(tmp_path):
    import subprocess
    import sys
    original = make_package(tmp_path)
    unpack = tmp_path/'unpack'
    with zipfile.ZipFile(original) as z:
        z.extractall(unpack)
    sid = 'BraTS20_Validation_001'
    folder = unpack/sid
    out = tmp_path/'packed.zip'
    script = Path(__file__).resolve().parents[1]/'scripts/package_saved_result.py'
    subprocess.run([sys.executable,str(script),'--case-dir',str(folder),'--result-dir',str(folder),'--out',str(out)],check=True,capture_output=True)
    case,pred,summary = load_saved_package(out)
    assert case.target is None and pred[2,2,2] == 3 and 'dice' not in summary
