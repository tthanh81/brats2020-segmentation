from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def create_figures(m6_history, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    baseline = pd.read_csv(root / 'results/extended_20epochs/metrics/training_history.csv')
    m6 = pd.read_csv(m6_history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    axes[0].plot(baseline.epoch, baseline.train_loss, label='M1 3D U-Net')
    axes[0].plot(m6.epoch, m6.mean_loss, label='M6 Swin UNETR')
    axes[0].set(xlabel='Epoch', ylabel='Training loss', title='DiceCE training loss')
    for frame, col, label in [(baseline, 'val_mean_dice', 'M1'), (m6, 'validation_mean_dice', 'M6')]:
        observed = frame.dropna(subset=[col])
        # Mark ONLY recorded validation epochs. Lines are visual guides.
        axes[1].plot(observed.epoch, observed[col], 'o--', label=label)
    axes[1].set(xlabel='Recorded epoch', ylabel='Validation Mean Dice', title='55 internal validation subjects')
    for ax in axes:
        ax.legend(); ax.grid(alpha=0.25)
    fig.savefig(out / 'training_validation.png', dpi=220)
    fig.savefig(out / 'training_validation.pdf')
    plt.close(fig)
    values = pd.read_csv(root / 'results/m1_m6_summary/validation_seven_model_means_summary.csv')
    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    model_col = 'model' if 'model' in values.columns else values.columns[0]
    ax.bar(values[model_col], values['mean_dice'], color=['#78a6c8'] * 6 + ['#dd8452'])
    ax.set(ylim=(0, 1), ylabel='Mean Dice', title='Seven configurations · same 55 validation subjects')
    for i, value in enumerate(values['mean_dice']):
        ax.text(i, value + .015, f'{value:.4f}', ha='center', fontsize=9)
    fig.savefig(out / 'validation_comparison.png', dpi=220)
    fig.savefig(out / 'validation_comparison.pdf')
    plt.close(fig)
    (out / 'README.txt').write_text('M6 validation recorded only at epochs 15 and 20. Dashed lines are guides, not unobserved measurements. Seven-model aggregate CSV is transcribed from verified historical outputs; consult its provenance README.\n', encoding='utf-8')
    print('Saved figures to', out)
