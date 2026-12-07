"""Browse exported MRI/mask packages. No torch, MONAI or model execution."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import tempfile
import zipfile

import nibabel as nib
import numpy as np

MODALITIES = ('t1', 't1ce', 't2', 'flair')
CATALOG = Path(__file__).resolve().parents[2] / 'resources/saved_results.json'
MAX_UNPACKED = 512 * 1024 * 1024
M6_SHA256 = '02a2930122c3994fa72342921c719f1f001d540f4fb2e106fe293607ed527421'


@dataclass
class SavedCase:
    subject_id: str
    image: np.ndarray
    reference: nib.Nifti1Image
    target: np.ndarray | None


def read_catalog(path=CATALOG):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    cases = data['cases']
    ids = [item['subject_id'] for item in cases]
    if len(ids) != len(set(ids)):
        raise ValueError('Danh sách có mã bệnh nhân trùng.')
    for sid in ids:
        if not re.fullmatch(r'BraTS20_(Training|Validation)_\d{3}', sid):
            raise ValueError('Mã bệnh nhân trong danh sách không hợp lệ.')
    return cases


def cache_package(entry, cache_dir='outputs/saved_cache'):
    """Only fetch the selected Drive archive, atomically, without login cookies."""
    import gdown
    sid, file_id = entry['subject_id'], entry['drive_file_id']
    if not re.fullmatch(r'BraTS20_(Training|Validation)_\d{3}', sid):
        raise ValueError('Mã bệnh nhân không hợp lệ.')
    if not re.fullmatch(r'[\w-]+', file_id):
        raise ValueError('Mã tệp Drive không hợp lệ.')
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f'{sid}_{file_id}.zip'
    expected_size = entry.get('size_bytes')
    if destination.is_file() and zipfile.is_zipfile(destination):
        if expected_size is None or destination.stat().st_size == expected_size:
            return destination
    with tempfile.TemporaryDirectory(dir=root) as temp:
        pending = Path(temp) / 'download.zip'
        try:
            gdown.download(id=file_id, output=str(pending), quiet=True,
                           use_cookies=False, timeout=30, retries=0)
        except Exception as exc:
            raise ValueError('Chưa tải được gói từ Drive. Kiểm tra quyền truy cập hoặc dùng gói ZIP đã tải.') from exc
        if not pending.is_file() or not zipfile.is_zipfile(pending):
            raise ValueError('Drive chưa trả về gói ZIP hợp lệ; có thể cần quyền truy cập.')
        if expected_size is not None and pending.stat().st_size != expected_size:
            raise ValueError('Dung lượng gói tải về không khớp danh sách.')
        pending.replace(destination)
    return destination


def _extract_package(archive, destination):
    """Export ZIPs have either one subject directory or files at the root."""
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        if len(infos) > 32 or sum(i.file_size for i in infos) > MAX_UNPACKED:
            raise ValueError('Gói vượt giới hạn số tệp hoặc dung lượng giải nén.')
        names = [i.filename for i in infos]
        if len(names) != len(set(names)):
            raise ValueError('Gói có đường dẫn trùng.')
        for info in infos:
            parts = info.filename.split('/')
            if (info.filename.startswith('/') or '\\' in info.filename
                    or '..' in parts or any(':' in p for p in parts)
                    or (info.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError('Đường dẫn trong ZIP không hợp lệ.')
        z.extractall(destination)
    summaries = list(Path(destination).rglob('summary.json'))
    if len(summaries) != 1:
        raise ValueError('Gói cần đúng một summary.json.')
    folder = summaries[0].parent
    checksum_file = folder / 'SHA256.json'
    if checksum_file.exists():
        checks = json.loads(checksum_file.read_text(encoding='utf-8'))
        for name, expected in checks.items():
            if Path(name).name != name or not isinstance(expected, str):
                raise ValueError('Danh sách SHA256 không hợp lệ.')
            candidate = folder / name
            if not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
                raise ValueError(f'SHA256 không khớp: {name}')
    return folder


def _nifti(folder, stem):
    candidates = [folder / f'{stem}.nii', folder / f'{stem}.nii.gz']
    found = [p for p in candidates if p.is_file()]
    if len(found) != 1:
        raise ValueError(f'Cần đúng một volume {stem}.nii(.gz).')
    return nib.load(found[0])


def load_saved_package(archive, expected_subject=None):
    """Load all arrays before temporary extraction is removed; never run inference."""
    with tempfile.TemporaryDirectory(prefix='brats_saved_') as temp:
        folder = _extract_package(archive, temp)
        summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
        if summary.get('checkpoint_sha256') != M6_SHA256:
            raise ValueError('Gói không ghi nhận trọng số M6 đã xác minh của dự án.')
        sid = summary.get('subject_id', '')
        if not re.fullmatch(r'BraTS20_(Training|Validation)_\d{3}', sid):
            raise ValueError('summary.json thiếu mã bệnh nhân hợp lệ.')
        if expected_subject is not None and sid != expected_subject:
            raise ValueError('Gói không thuộc bệnh nhân đã chọn.')
        volumes = [_nifti(folder, f'{sid}_{key}') for key in MODALITIES]
        ref = volumes[-1]
        if len(ref.shape) != 3 or not np.isfinite(ref.affine).all() or abs(np.linalg.det(ref.affine[:3, :3])) < 1e-8:
            raise ValueError('Hình học MRI không hợp lệ.')

        def array(nii, labels=False):
            if nii.shape != ref.shape or not np.allclose(nii.affine, ref.affine, rtol=0, atol=1e-4):
                raise ValueError('MRI và mask không khớp kích thước/affine.')
            raw = nii.get_fdata(dtype=np.float32, caching='unchanged')
            if not np.isfinite(raw).all():
                raise ValueError('Volume chứa giá trị không hữu hạn.')
            if labels:
                if not np.isin(raw, [0, 1, 2, 4]).all():
                    raise ValueError('Mask phải dùng nhãn gốc 0, 1, 2, 4.')
                raw = raw.astype(np.uint8)
                raw[raw == 4] = 3
            return raw

        images = np.stack([array(nii) for nii in volumes])
        pred = array(_nifti(folder, 'prediction'), labels=True)
        has_gt = any((folder / f'{sid}_seg{ext}').is_file() for ext in ('.nii', '.nii.gz'))
        target = array(_nifti(folder, f'{sid}_seg'), labels=True) if has_gt else None
        # Do not show an inherited/incorrect metric when the package has no GT.
        if not has_gt:
            summary.pop('dice', None)
        elif 'dice' in summary:
            values = list(summary['dice'].values())
            if not all(isinstance(v, (int, float)) and np.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError('Điểm Dice trong gói không hợp lệ.')
        summary['ground_truth_available'] = has_gt
        # Copy the reference geometry; no reference to a deleted temporary file.
        reference = nib.Nifti1Image(np.zeros(ref.shape, np.uint8), ref.affine, ref.header.copy())
    return SavedCase(sid, images, reference, target), pred, summary
