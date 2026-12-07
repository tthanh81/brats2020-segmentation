"""Download two fixed demo cases and optionally the public frozen M6 checkpoint.

Uses the official kagglehub client; never handles browser cookies or prints keys.
"""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.predict import M6_SHA256, sha256


M6_URL = 'https://github.com/tthanh81/brats2020-segmentation/releases/download/m6-demo-v1/best.pt'


def download_checkpoint(checkpoint):
    checkpoint = Path(checkpoint)
    if checkpoint.is_file():
        if sha256(checkpoint) != M6_SHA256:
            raise ValueError('Checkpoint SHA256 mismatch; existing file was not replaced.')
        return
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=checkpoint.parent, suffix='.part', delete=False) as target:
            temporary = Path(target.name)
            with urllib.request.urlopen(M6_URL, timeout=120) as source:
                shutil.copyfileobj(source, target)
        if sha256(temporary) != M6_SHA256:
            raise ValueError('Downloaded checkpoint SHA256 mismatch.')
        temporary.replace(checkpoint)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data/demo')
    parser.add_argument('--checkpoint', default='checkpoints/m6_epoch20/best.pt')
    parser.add_argument('--include-checkpoint', action='store_true', help='Download the verified M6 checkpoint from GitHub Releases')
    parser.add_argument('--checkpoint-only', action='store_true', help='Download only M6; no Kaggle MRI download')
    args = parser.parse_args()
    if args.checkpoint_only:
        download_checkpoint(args.checkpoint)
        print('PASS: fixed M6 checkpoint SHA256 verified.')
        return
    import kagglehub
    for subject, collection, has_gt in [
        ('BraTS20_Training_002', 'Training', True),
        ('BraTS20_Validation_001', 'Validation', False),
    ]:
        out = Path(args.data_dir) / subject
        out.mkdir(parents=True, exist_ok=True)
        for key in ['t1', 't1ce', 't2', 'flair'] + (['seg'] if has_gt else []):
            name = f'{subject}_{key}.nii'
            dest = out / name
            if dest.is_file():
                print('Exists:', dest)
                continue
            remote = f'BraTS2020_{collection}Data/MICCAI_BraTS2020_{collection}Data/{subject}/{name}'
            cached = kagglehub.dataset_download('awsaf49/brats20-dataset-training-validation', path=remote)
            shutil.copy2(cached, dest)
            print('Ready:', dest)
    checkpoint = Path(args.checkpoint)
    if args.include_checkpoint and not checkpoint.is_file():
        download_checkpoint(checkpoint)
    if checkpoint.is_file():
        if sha256(checkpoint) != M6_SHA256:
            raise ValueError('Checkpoint SHA256 mismatch.')
        print('PASS: fixed M6 checkpoint SHA256 verified.')
    else:
        print('Demo data ready. Run with --checkpoint-only to download M6 from GitHub Releases.')


if __name__ == '__main__':
    main()
