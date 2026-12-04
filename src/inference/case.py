"""Load a preprocessed BraTS case, with or without an annotation."""
from dataclasses import dataclass
from pathlib import Path
import re

import nibabel as nib
import numpy as np
import torch

from src.data.preprocessing import MODALITIES, normalize_mri, remap_brats_labels


@dataclass
class MRICase:
    subject_id: str
    image: torch.Tensor
    reference: nib.Nifti1Image
    paths: dict
    target: torch.Tensor | None = None


def discover_case(folder):
    folder = Path(folder)
    files = list(folder.glob('*.nii')) + list(folder.glob('*.nii.gz'))
    paths = {}
    prefixes = set()
    for key in [*MODALITIES, 'seg']:
        hits = [p for p in files if re.search(r'_' + key + r'\.nii(?:\.gz)?$', p.name, re.I)]
        if len(hits) > 1:
            raise ValueError(f'Có nhiều tệp {key}; chỉ chọn một bệnh nhân.')
        if not hits:
            if key == 'seg':
                continue
            raise ValueError(f'Thiếu volume {key.upper()} trong {folder.name}.')
        paths[key] = hits[0]
        prefixes.add(re.sub(r'_' + key + r'\.nii(?:\.gz)?$', '', hits[0].name, flags=re.I))
    if len(prefixes) != 1:
        raise ValueError('Tên các volume thuộc các bệnh nhân khác nhau.')
    return paths, prefixes.pop()


def load_case(paths, subject_id='case', include_target=True):
    if not all(key in paths for key in MODALITIES):
        raise ValueError('Cần đủ T1, T1ce, T2 và FLAIR; không điền kênh thiếu.')
    volumes = {key: nib.load(str(paths[key])) for key in MODALITIES}
    ref = volumes['flair']
    if len(ref.shape) != 3 or any(n < 96 for n in ref.shape):
        raise ValueError('Cần volume 3D, mỗi chiều ít nhất 96 voxel.')
    if not np.isfinite(ref.affine).all() or abs(np.linalg.det(ref.affine[:3, :3])) < 1e-8:
        raise ValueError('Affine MRI không hợp lệ.')
    # The locked model expects the already registered, skull-stripped BraTS data.
    # Reject different spacing rather than silently resampling a clinical scan.
    if not np.allclose(nib.affines.voxel_sizes(ref.affine), (1, 1, 1), atol=1e-4):
        raise ValueError('Demo dùng MRI BraTS đã tiền xử lý ở độ phân giải 1 mm.')
    channels = []
    for key in MODALITIES:
        nii = volumes[key]
        if nii.shape != ref.shape or not np.allclose(nii.affine, ref.affine, rtol=0, atol=1e-4):
            raise ValueError(f'{key.upper()}: kích thước hoặc affine không khớp FLAIR.')
        channels.append(normalize_mri(nii.get_fdata(dtype=np.float32, caching='unchanged'), key))
    target = None
    if include_target and 'seg' in paths:
        gt = nib.load(str(paths['seg']))
        if gt.shape != ref.shape or not np.allclose(gt.affine, ref.affine, rtol=0, atol=1e-4):
            raise ValueError('Ground truth không khớp hình học MRI.')
        raw = gt.get_fdata(dtype=np.float32, caching='unchanged')
        # Validate BEFORE uint8 conversion in the historical helper.
        if not np.isfinite(raw).all() or not np.isin(raw, [0, 1, 2, 4]).all():
            raise ValueError('Ground truth BraTS phải chứa các nhãn 0, 1, 2, 4.')
        target = torch.from_numpy(remap_brats_labels(raw))
    return MRICase(subject_id, torch.from_numpy(np.stack(channels)), ref,
                   {k: str(v) for k, v in paths.items()}, target)


def load_case_folder(folder, include_target=True):
    paths, subject_id = discover_case(folder)
    return load_case(paths, subject_id, include_target)
