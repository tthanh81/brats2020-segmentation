"""Bundle an EXISTING prediction with its MRI; never runs a model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference.saved_results import load_saved_package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-dir', required=True, type=Path)
    parser.add_argument('--result-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out đã tồn tại; chọn tên mới để giữ kết quả cũ.')
    summary_path = args.result_dir/'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    sid = summary['subject_id']
    files = list(args.case_dir.glob(f'{sid}_*.nii')) + list(args.case_dir.glob(f'{sid}_*.nii.gz'))
    prediction = [p for p in (args.result_dir/'prediction.nii', args.result_dir/'prediction.nii.gz') if p.is_file()]
    if len(prediction) != 1:
        parser.error('Cần đúng một prediction.nii(.gz) đã xuất.')
    files += prediction + [summary_path]
    if (args.result_dir/'comparison.png').is_file():
        files.append(args.result_dir/'comparison.png')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        archive = Path(temp)/'package.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            checks = {}
            for f in files:
                checks[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
                z.write(f, f'{sid}/{f.name}')
            z.writestr(f'{sid}/SHA256.json', json.dumps(checks,indent=2))
        # Verify all modalities, geometry, labels, provenance and checksums.
        load_saved_package(archive,expected_subject=sid)
        archive.replace(args.out)
    print('Đã đóng gói kết quả có sẵn:',args.out)


if __name__ == '__main__':
    main()
