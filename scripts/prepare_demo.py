"""Download two fixed demo cases and optionally the owner's private M6 checkpoint.

Uses the official kagglehub client; never handles browser cookies or prints keys.
"""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.predict import M6_SHA256, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data/demo')
    parser.add_argument('--checkpoint', default='checkpoints/m6_epoch20/best.pt')
    parser.add_argument('--include-checkpoint', action='store_true', help='Requires access to private Kaggle dataset')
    args = parser.parse_args()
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
        cached = kagglehub.dataset_download('tthanhh811/brats2020-m6-epoch20-seed42', path='best.pt')
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, checkpoint)
    if checkpoint.is_file():
        if sha256(checkpoint) != M6_SHA256:
            raise ValueError('Checkpoint SHA256 mismatch.')
        print('PASS: fixed M6 checkpoint SHA256 verified.')
    else:
        print('Demo data ready. Download best.pt from your private M6 Kaggle dataset before inference.')


if __name__ == '__main__':
    main()
