"""Single entry point for the report/demo package; nothing runs on import."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='BraTS2020 train / validation / single-case demo')
    sub = parser.add_subparsers(dest='command', required=True)
    verify = sub.add_parser('verify', help='Verify and strictly load the frozen M6 checkpoint')
    verify.add_argument('--checkpoint', required=True)
    verify.add_argument('--device', default='cpu')
    pred = sub.add_parser('predict', help='Predict one case; mask is optional')
    pred.add_argument('--case-dir', required=True)
    pred.add_argument('--checkpoint', required=True)
    pred.add_argument('--out', required=True, help='New output directory')
    pred.add_argument('--device', default='auto')
    pred.add_argument('--without-label', action='store_true')
    train = sub.add_parser('train', help='Start a NEW explicit training run (not used for the demo)')
    train.add_argument('--model', choices=['M1', 'M2', 'M3', 'M4a', 'M4b', 'M5', 'M6'], required=True)
    train.add_argument('--data-root', required=True)
    train.add_argument('--manifest', default='splits/split_manifest_seed42.csv')
    train.add_argument('--out', required=True)
    train.add_argument('--epochs', type=int, default=20)
    train.add_argument('--workers', type=int, default=2)
    train.add_argument('--device', default='auto')
    train.add_argument('--resume', action='store_true')
    train.add_argument('--init-checkpoint', help='M1 epoch-10 checkpoint, required for M2–M5')
    train.add_argument('--init-sha256', help='Verified SHA256 of the historical init checkpoint')
    evaluate = sub.add_parser('evaluate', help='Evaluate a new-run M1/M6 checkpoint')
    evaluate.add_argument('--checkpoint', required=True)
    evaluate.add_argument('--data-root', required=True)
    evaluate.add_argument('--manifest', default='splits/split_manifest_seed42.csv')
    evaluate.add_argument('--split', choices=['internal_validation', 'test'], default='internal_validation')
    evaluate.add_argument('--allow-test', action='store_true')
    evaluate.add_argument('--frozen-m6', action='store_true', help='Load known historical M6 checkpoint')
    evaluate.add_argument('--out', required=True)
    evaluate.add_argument('--device', default='auto')
    plot = sub.add_parser('plot', help='Create report figures from saved CSV (no inference)')
    plot.add_argument('--m6-history', required=True)
    plot.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command in ('verify', 'predict'):
        from src.inference.predict import load_m6, predict_case, save_prediction, M6_SHA256
        model, device = load_m6(args.checkpoint, args.device)
        if args.command == 'verify':
            print(json.dumps({'status': 'PASS', 'strict_load': True, 'epoch': 20,
                              'parameters': sum(p.numel() for p in model.parameters()),
                              'sha256': M6_SHA256, 'device': str(device)}, indent=2))
            return
        from src.inference.case import load_case_folder
        from src.inference.visualize import slice_figure
        if Path(args.out).exists():
            parser.error('--out must be a new directory to preserve previous results')
        case = load_case_folder(args.case_dir, not args.without_label)
        prediction, elapsed = predict_case(model, case, device)
        summary = save_prediction(case, prediction, args.out, elapsed, device)
        fig = slice_figure(case, prediction)
        fig.savefig(Path(args.out) / 'comparison.png', dpi=180)
        print(json.dumps(summary, indent=2))
    elif args.command == 'train':
        from src.training.runner import train_run
        train_run(args)
    elif args.command == 'evaluate':
        from src.training.runner import evaluate_run
        evaluate_run(args)
    elif args.command == 'plot':
        from src.reporting.figures import create_figures
        create_figures(args.m6_history, args.out)


if __name__ == '__main__':
    main()
