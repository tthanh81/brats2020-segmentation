"""New CLI orchestration of the historical experiment recipes.

This runner is not the source of the historical M1–M6 numbers. It never runs
on import, never automatically tests, and refuses to overwrite another run.
"""
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import BraTSVolumeDataset
from src.data.patches import RandomPatchDataset
from src.data.patches_class_balanced import ClassBalancedRandomPatchDataset
from src.data.augmentation import BraTSPatchAugmentation
from src.models.unet3d import build_unet3d, build_loss
from src.models.swin_unetr import build_swin_unetr
from src.models.m4a_combined_loss import M4ACombinedLoss, M4A_LOSS_CONFIG
from src.training.engine import train_one_epoch
from src.evaluation.validation import validate_model
from src.inference.predict import choose_device, load_m6, sha256


def atomic_save(path, payload):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def read_manifest(path):
    frame = pd.read_csv(path)
    if frame['subject_id'].duplicated().any() or frame['split'].value_counts().to_dict() != {
        'train': 257, 'internal_validation': 55, 'test': 56,
    }:
        raise ValueError('Expected fixed seed-42 manifest with unique 257/55/56 subjects.')
    if not frame['seed'].eq(42).all():
        raise ValueError('Split seed must be 42.')
    return frame


def build_model(model_id):
    return build_swin_unetr() if model_id == 'M6' else build_unet3d()


def train_run(args):
    if not 1 <= args.epochs <= 20:
        raise ValueError('This recipe supports epochs 1–20.')
    out = Path(args.out)
    last = out / 'latest.pt'
    if out.exists() and not args.resume:
        raise FileExistsError('Use a NEW output directory, or --resume for this CLI run.')
    if args.resume and not last.is_file():
        raise FileNotFoundError('Resume requires latest.pt from this CLI.')
    extension = args.model not in ('M1', 'M6')
    if extension and not args.resume and not (args.init_checkpoint and args.init_sha256):
        raise ValueError('M2–M5 need --init-checkpoint and its verified --init-sha256 (M1 epoch 10).')
    if extension and args.epochs < 11:
        raise ValueError('M2–M5 continue from M1 epoch 10; final epoch must be >=11.')
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = choose_device(args.device)
    frame = read_manifest(args.manifest)
    model = build_model(args.model).to(device)
    criterion = (M4ACombinedLoss(M4A_LOSS_CONFIG) if args.model in ('M4a', 'M5') else build_loss()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    scheduler = None
    start, global_step, best, history = 1, 0, None, []
    if extension and not args.resume:
        if sha256(args.init_checkpoint) != args.init_sha256:
            raise ValueError('Init checkpoint SHA256 mismatch.')
        source = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        if int(source['epoch']) != 10:
            raise ValueError('Controlled extension must start from M1 epoch 10.')
        model.load_state_dict(source['model_state_dict'], strict=True)
        optimizer.load_state_dict(source['optimizer_state_dict'])
        scaler.load_state_dict(source['scaler_state_dict'])
        for group in optimizer.param_groups:
            group['lr'] = 1e-4
        start, global_step = 11, int(source.get('global_step', 0))
        best = float(source['best_val_dice'])
        del source
    if args.model in ('M3', 'M5'):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
    config = {
        'model_id': args.model, 'seed': 42, 'epochs': args.epochs, 'workers': args.workers,
        'manifest_sha256': sha256(args.manifest), 'patch_size': [96, 96, 96],
        'pos_prob': 0.5, 'validation_epochs': [5, 10, 15, 20] if args.model == 'M1' else [15, 20],
        'initialization': 'M1_epoch10' if extension else 'scratch',
        'init_checkpoint_sha256': args.init_sha256,
        'torch_version': str(torch.__version__), 'runner': 'submission_cli_v1',
    }
    loader_gen = torch.Generator().manual_seed(42)
    if args.resume:
        payload = torch.load(last, map_location='cpu', weights_only=True)
        if payload.get('runner') != 'submission_cli_v1':
            raise ValueError('Use historical notebooks to resume historical runs.')
        # The new runner resumes only its own immutable recipe, with identical budget.
        for key in ('model_id', 'seed', 'epochs', 'workers', 'manifest_sha256'):
            if payload['config'][key] != config[key]:
                raise ValueError(f'Resume config mismatch: {key}')
        config = payload['config']
        model.load_state_dict(payload['model_state_dict'], strict=True)
        optimizer.load_state_dict(payload['optimizer_state_dict'])
        scaler.load_state_dict(payload['scaler_state_dict'])
        if scheduler is not None:
            scheduler.load_state_dict(payload['scheduler_state_dict'])
        start, global_step, best = payload['epoch'] + 1, payload['global_step'], payload['best_val_dice']
        history = payload['history']
        torch.set_rng_state(payload['torch_rng_state'])
        random.setstate(payload['python_rng_state'])
        np.random.set_state(('MT19937', np.array(payload['numpy_rng_keys'], dtype=np.uint32), *payload['numpy_rng_tail']))
        loader_gen.set_state(payload['loader_rng_state'])
        if device.type == 'cuda' and payload['cuda_rng_state']:
            torch.cuda.set_rng_state_all(payload['cuda_rng_state'])
    train = BraTSVolumeDataset(frame[frame.split.eq('train')], args.data_root)
    val = BraTSVolumeDataset(frame[frame.split.eq('internal_validation')], args.data_root)
    patch_cls = ClassBalancedRandomPatchDataset if args.model == 'M4b' else RandomPatchDataset
    patches = patch_cls(train, patch_size=(96, 96, 96), pos_prob=.5,
                        augmentation=BraTSPatchAugmentation() if args.model == 'M2' else None)
    loader = DataLoader(patches, batch_size=1, shuffle=True, num_workers=args.workers,
                        pin_memory=device.type == 'cuda', generator=loader_gen,
                        persistent_workers=False)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    for epoch in range(start, args.epochs + 1):
        result = train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch)
        global_step += result['optimizer_steps']
        row = {'epoch': epoch, **result, 'lr': optimizer.param_groups[0]['lr']}
        improved = False
        if epoch in config['validation_epochs']:
            summary, per_case = validate_model(model, val, device)
            per_case.to_csv(out / f'validation_epoch_{epoch:02}.csv', index=False)
            row.update({f'validation_{k}': summary[k] for k in ('WT', 'TC', 'ET', 'mean_dice')})
            if best is None or summary['mean_dice'] > best:
                best, improved = summary['mean_dice'], True
        history.append(row)
        if scheduler:
            scheduler.step()
        numpy_rng = np.random.get_state()
        state = {
            'runner': 'submission_cli_v1', 'model_id': args.model, 'config': config,
            'epoch': epoch, 'global_step': global_step, 'best_val_dice': best,
            'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(), 'history': history,
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'torch_rng_state': torch.get_rng_state(), 'loader_rng_state': loader_gen.get_state(),
            'python_rng_state': random.getstate(), 'numpy_rng_keys': numpy_rng[1].tolist(),
            'numpy_rng_tail': list(numpy_rng[2:]),
            'cuda_rng_state': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
        }
        atomic_save(last, state)
        if epoch == 10 and args.model == 'M1':
            atomic_save(out / 'epoch10.pt', state)
        if improved:
            atomic_save(out / 'best.pt', state)
        pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)
        print(f'Epoch {epoch} saved. Validation best: {best}')


def evaluate_run(args):
    if args.split == 'test' and not args.allow_test:
        raise ValueError('Test requires --allow-test and a preselected frozen checkpoint.')
    out = Path(args.out)
    if out.exists():
        raise FileExistsError('Evaluation output must be a new directory.')
    if args.frozen_m6:
        model, device = load_m6(args.checkpoint, args.device)
    else:
        payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if payload.get('runner') != 'submission_cli_v1':
            raise ValueError('Expected new-run checkpoint, or use --frozen-m6.')
        model = build_model(payload['model_id'])
        model.load_state_dict(payload['model_state_dict'], strict=True)
        device = choose_device(args.device)
        model.to(device).eval()
    frame = read_manifest(args.manifest)
    dataset = BraTSVolumeDataset(frame[frame.split.eq(args.split)], args.data_root)
    summary, details = validate_model(model, dataset, device)
    out.mkdir(parents=True)
    details.to_csv(out / 'per_subject.csv', index=False)
    summary.update({'split': args.split, 'checkpoint_sha256': sha256(args.checkpoint)})
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
