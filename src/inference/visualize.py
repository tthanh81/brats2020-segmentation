"""Consistent MRI / prediction / optional ground-truth slice panels."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

COLORS = ['#000000', '#e45756', '#4c78a8', '#f2cf5b']
NAMES = ['NCR/NET', 'ED', 'ET']


def slice_figure(case, prediction, axis=2, index=None, modality=3, show_mri=True):
    pred = np.asarray(prediction)
    gt = None if case.target is None else np.asarray(case.target)
    if axis not in (0, 1, 2):
        raise ValueError('axis must be 0, 1 or 2')
    if index is None:
        areas = (pred > 0).sum(axis=tuple(i for i in range(3) if i != axis))
        index = int(areas.argmax()) if areas.any() else pred.shape[axis] // 2
    if not 0 <= index < pred.shape[axis]:
        raise ValueError('Slice index out of range')
    image = np.rot90(np.take(np.asarray(case.image[modality]), index, axis=axis))
    p = np.rot90(np.take(pred, index, axis=axis))
    panels = ([('MRI', None)] if show_mri else []) + [('Prediction', p)]
    if gt is not None:
        panels.append(('Ground truth', np.rot90(np.take(gt, index, axis=axis))))
    fig = Figure(figsize=(5 * len(panels), 5), layout='constrained')
    axes = np.atleast_1d(fig.subplots(1, len(panels)))
    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    finite_foreground = image[image != 0]
    vmin, vmax = np.percentile(finite_foreground, [1, 99]) if finite_foreground.size else (0, 1)
    for ax, (title, mask) in zip(axes, panels):
        ax.set_facecolor('black')
        ax.imshow(np.ma.masked_equal(image, 0), cmap='gray', vmin=vmin, vmax=vmax)
        if mask is not None:
            ax.imshow(np.ma.masked_equal(mask, 0), cmap=cmap, norm=norm, alpha=0.6, interpolation='nearest')
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle(f'{case.subject_id} | {("T1", "T1ce", "T2", "FLAIR")[modality]} | axis={axis}, slice={index}')
    fig.legend(handles=[Patch(color=COLORS[i + 1], label=n) for i, n in enumerate(NAMES)], loc='outside lower center', ncol=3)
    return fig


def multimodal_figure(case, axis=2, index=None):
    """Four synchronized input modalities; rendering only, never inference."""
    if axis not in (0, 1, 2):
        raise ValueError('axis must be 0, 1 or 2')
    if index is None:
        index = case.reference.shape[axis] // 2
    if not 0 <= index < case.reference.shape[axis]:
        raise ValueError('Slice index out of range')
    fig = Figure(figsize=(16, 4.2), layout='constrained')
    axes = np.atleast_1d(fig.subplots(1, 4))
    from matplotlib import colormaps
    cmap = colormaps['gray'].copy()
    cmap.set_bad('black')
    for modality, (ax, name) in enumerate(zip(axes, ('T1', 'T1ce', 'T2', 'FLAIR'))):
        image = np.rot90(np.take(np.asarray(case.image[modality]), index, axis=axis))
        values = image[image != 0]
        vmin, vmax = np.percentile(values, [1, 99]) if values.size else (0, 1)
        ax.imshow(np.ma.masked_equal(image, 0), cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(name)
        ax.axis('off')
    return fig
