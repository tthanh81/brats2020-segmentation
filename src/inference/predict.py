"""Locked M6 inference matching the original evaluation protocol."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference

from src.evaluation.metrics import brats_dice_scores
from src.models.swin_unetr import build_swin_unetr

M6_SHA256 = '02a2930122c3994fa72342921c719f1f001d540f4fb2e106fe293607ed527421'
PROTOCOL_SHA256 = 'be5c2e85f231c122f90bc07383783abeb064df0bca85a7a8d1edcf74a7d19f4b'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def choose_device(name='auto'):
    if name == 'auto':
        name = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA không khả dụng; chọn CPU hoặc cài PyTorch CUDA.')
    if device.type not in ('cuda', 'cpu'):
        raise ValueError('Demo đã kiểm tra trên CPU/CUDA.')
    if device.type == 'cpu':
        torch.set_num_threads(min(8, torch.get_num_threads()))
    return device


def load_m6(checkpoint, device='auto'):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Không thấy checkpoint: {checkpoint}')
    actual_sha = sha256(checkpoint)
    if actual_sha != M6_SHA256:
        raise ValueError('SHA256 không khớp best.pt M6 đã chọn. Không nạp tệp khác.')
    if importlib.metadata.version('monai') != '1.6.1':
        raise ValueError('Cần MONAI 1.6.1 cho checkpoint M6 đã khóa.')
    # This historical checkpoint includes NumPy/Python RNG state. Full unpickling
    # is allowed ONLY after the exact known project checkpoint hash is verified.
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload['epoch'] != 20 or payload['config_sha256'] != PROTOCOL_SHA256:
        raise ValueError('Epoch/protocol checkpoint không khớp M6.')
    model = build_swin_unetr()
    model.load_state_dict(payload['model_state_dict'], strict=True)
    if sum(p.numel() for p in model.parameters()) != 15705646:
        raise ValueError('Kiến trúc M6 không khớp.')
    del payload
    device = choose_device(device)
    model.to(device).eval().requires_grad_(False)
    return model, device


def predict_case(model, case, device):
    device = torch.device(device)
    start = time.perf_counter()
    model.eval()
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'
    ):
        logits = sliding_window_inference(
            inputs=case.image.unsqueeze(0), roi_size=(96, 96, 96),
            sw_batch_size=1, predictor=model, overlap=0.25, mode='gaussian',
            sw_device=device, device=torch.device('cpu'),
        )
        prediction = logits.argmax(1).squeeze(0).to(torch.uint8)
    if tuple(prediction.shape) != tuple(case.reference.shape):
        raise RuntimeError('Prediction không giữ nguyên kích thước MRI.')
    return prediction, time.perf_counter() - start


def original_labels(prediction):
    output = np.asarray(prediction, dtype=np.uint8).copy()
    output[output == 3] = 4
    return output


def save_prediction(case, prediction, out_dir, elapsed, device):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    header = case.reference.header.copy()
    header.set_data_dtype(np.uint8)
    image = nib.Nifti1Image(original_labels(prediction), case.reference.affine, header)
    image.set_qform(case.reference.get_qform(), int(case.reference.header['qform_code']))
    image.set_sform(case.reference.get_sform(), int(case.reference.header['sform_code']))
    nib.save(image, out_dir / 'prediction.nii.gz')
    summary = {
        'subject_id': case.subject_id, 'model': 'M6 SwinUNETR', 'checkpoint_epoch': 20,
        'checkpoint_sha256': M6_SHA256, 'protocol_sha256': PROTOCOL_SHA256,
        'modalities': ['t1', 't1ce', 't2', 'flair'],
        'shape': list(case.reference.shape), 'voxel_spacing_mm': list(map(float, nib.affines.voxel_sizes(case.reference.affine))),
        'saved_mask_labels': [0, 1, 2, 4], 'prediction_is_ground_truth': False,
        'ground_truth_available': case.target is not None,
        'inference_seconds': elapsed, 'device': str(device),
        'torch_version': torch.__version__, 'monai_version': importlib.metadata.version('monai'),
        'input_sha256': {k: sha256(v) for k, v in case.paths.items()},
    }
    if case.target is not None:
        scores = brats_dice_scores(prediction, case.target)
        summary['dice'] = {**scores, 'mean_dice': sum(scores.values()) / 3}
        summary['empty_mask_convention'] = 'both empty=1; one empty=0'
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary
