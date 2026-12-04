from pathlib import Path
from types import SimpleNamespace
import json

import nibabel as nib
import numpy as np
import pytest
import torch

from src.inference.case import load_case_folder, discover_case
from src.inference.predict import load_m6, predict_case, save_prediction
from src.training.runner import atomic_save


@pytest.fixture
def case_dir(tmp_path):
    rng = np.random.default_rng(1)
    data = rng.normal(size=(96, 96, 96)).astype(np.float32)
    data[:3] = 0
    for k in ['t1', 't1ce', 't2', 'flair']:
        nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / f'case_{k}.nii.gz')
    gt = np.zeros_like(data, dtype=np.uint8)
    gt[20:30, 20:30, 20:30] = 4
    nib.save(nib.Nifti1Image(gt, np.eye(4)), tmp_path / 'case_seg.nii.gz')
    return tmp_path


def test_label_does_not_change_model_input(case_dir):
    labelled = load_case_folder(case_dir)
    unlabelled = load_case_folder(case_dir, include_target=False)
    assert torch.equal(labelled.image, unlabelled.image)
    assert unlabelled.target is None
    assert set(labelled.target.unique().tolist()) == {0, 3}
    assert labelled.image.shape == (4, 96, 96, 96)
    assert (labelled.image[:, :3] == 0).all()


def test_missing_modality(case_dir):
    (case_dir / 'case_t2.nii.gz').unlink()
    with pytest.raises(ValueError, match='Thiếu volume T2'):
        load_case_folder(case_dir)


def test_different_subjects_rejected(case_dir):
    (case_dir / 'case_t1.nii.gz').rename(case_dir / 'other_t1.nii.gz')
    with pytest.raises(ValueError, match='bệnh nhân khác'):
        discover_case(case_dir)


def test_affine_mismatch_rejected(case_dir):
    p = case_dir / 'case_t1.nii.gz'
    img = nib.load(p)
    aff = np.eye(4); aff[0, 3] = 1
    nib.save(nib.Nifti1Image(img.get_fdata(), aff), p)
    with pytest.raises(ValueError, match='affine'):
        load_case_folder(case_dir)


@pytest.mark.parametrize('bad', [256, -1, 1.5, np.nan])
def test_invalid_gt_before_uint8_cast(case_dir, bad):
    x = np.zeros((96, 96, 96), dtype=np.float32); x[0, 0, 0] = bad
    nib.save(nib.Nifti1Image(x, np.eye(4)), case_dir / 'case_seg.nii.gz')
    with pytest.raises(ValueError, match='Ground truth BraTS'):
        load_case_folder(case_dir)
    assert load_case_folder(case_dir, include_target=False).target is None


def test_export_geometry_and_original_labels(case_dir):
    case = load_case_folder(case_dir)
    summary = save_prediction(case, case.target, case_dir / 'result', .1, 'cpu')
    result = nib.load(case_dir / 'result/prediction.nii.gz')
    assert result.shape == case.reference.shape
    np.testing.assert_allclose(result.affine, case.reference.affine)
    assert set(np.unique(result.get_fdata())) == {0, 4}
    assert summary['dice']['mean_dice'] == 1
    assert not summary['prediction_is_ground_truth']
    with pytest.raises(FileExistsError):
        save_prediction(case, case.target, case_dir / 'result', .1, 'cpu')


def test_unlabelled_inference_and_no_fabricated_metric(case_dir):
    class FixedPredictor(torch.nn.Module):
        def forward(self, x):
            y = torch.zeros_like(x)
            y[:, 3] = 1
            return y
    case = load_case_folder(case_dir, include_target=False)
    prediction, seconds = predict_case(FixedPredictor(), case, torch.device('cpu'))
    assert prediction.shape == (96, 96, 96)
    assert (prediction == 3).all()
    summary = save_prediction(case, prediction, case_dir / 'result', seconds, 'cpu')
    assert 'dice' not in summary
    assert summary['ground_truth_available'] is False


def test_unknown_checkpoint_not_unpickled(tmp_path, monkeypatch):
    ckpt = tmp_path / 'bad.pt'; ckpt.write_bytes(b'not-a-checkpoint')
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: pytest.fail('Must verify SHA before unpickling'))
    with pytest.raises(ValueError, match='SHA256'):
        load_m6(ckpt)


def test_new_checkpoint_safe_roundtrip(tmp_path):
    payload = {'config': {'torch_version': str(torch.__version__)},
               'state': torch.tensor([1]), 'history': [{'epoch': 1, 'loss': .2}]}
    atomic_save(tmp_path / 'latest.pt', payload)
    restored = torch.load(tmp_path / 'latest.pt', weights_only=True)
    assert restored['history'] == payload['history']


def test_streamlit_initial_page():
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / 'app.py')).run(timeout=30)
    assert not app.exception
    assert app.button[0].label == 'Chạy phân đoạn'


def test_streamlit_missing_files_error():
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / 'app.py')).run(timeout=30)
    app.text_input[1].set_value('/missing-brats-case').run(timeout=30)
    app.button[0].click().run(timeout=30)
    assert not app.exception
    assert any('Thiếu volume T1' in x.value for x in app.error)


def test_four_modalities_share_slice(case_dir):
    from src.inference.visualize import multimodal_figure
    case = load_case_folder(case_dir)
    for axis in (0, 1, 2):
        fig = multimodal_figure(case, axis=axis, index=17)
        assert [ax.get_title() for ax in fig.axes] == ['T1', 'T1ce', 'T2', 'FLAIR']
        for channel, ax in enumerate(fig.axes):
            expected = np.rot90(np.take(np.asarray(case.image[channel]), 17, axis=axis))
            np.testing.assert_array_equal(np.asarray(ax.images[0].get_array()), expected)


def test_view_controls_never_repeat_inference(case_dir, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    import src.inference.predict as inference
    calls = {'load': 0, 'predict': 0}

    def fake_load(*args, **kwargs):
        calls['load'] += 1
        return object(), torch.device('cpu')

    def fake_predict(model, case, device):
        calls['predict'] += 1
        return torch.zeros(case.reference.shape, dtype=torch.uint8), .1

    monkeypatch.setattr(inference, 'load_m6', fake_load)
    monkeypatch.setattr(inference, 'predict_case', fake_predict)
    st.cache_resource.clear()
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(case_dir)
    app = AppTest.from_file(str(root / 'app.py')).run(timeout=30)
    app.text_input[1].set_value(str(case_dir)).run(timeout=30)
    app.button[0].click().run(timeout=30)
    assert not app.exception and not app.error
    assert calls == {'load': 1, 'predict': 1}
    assert [x.value for x in app.subheader] == [
        'Bốn MRI đầu vào — cùng một lát cắt', 'Kết quả phân đoạn trên nền FLAIR'
    ]
    app.slider[0].set_value(12).run(timeout=30)
    assert not app.exception
    axis_control = next(box for box in app.selectbox if box.label == 'Mặt phẳng theo trục dữ liệu')
    axis_control.select('Trục 1').run(timeout=30)
    assert not app.exception
    assert calls == {'load': 1, 'predict': 1}
    assert len(app.metric) == 4
    app.checkbox[0].uncheck().run(timeout=30)
    assert not app.metric
    assert calls['predict'] == 1
    st.cache_resource.clear()
