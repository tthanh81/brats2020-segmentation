# Demo verification, 2026-12-04

The new package was verified with the actual frozen M6 checkpoint, not random
weights. The checkpoint SHA256 matched the final selection record and its
`state_dict` loaded with `strict=True` (15,705,646 parameters, epoch 20).

Two complete 240 × 240 × 155 single-case inferences were executed: one internal
validation case with a reference mask, and one official-validation case without
a supplied mask. No 56-case test was rerun. Output NIfTI geometry was preserved
and model label 3 was exported as original BraTS label 4. The unlabelled result
contained no fabricated Dice score.

The labelled-case regional Dice values differed from its historical CUDA/AMP
validation row by at most 0.000050013. The current runtime is CPU float32,
Python 3.12.16 / PyTorch 2.15.0+cpu / MONAI 1.6.1 / einops 0.8.2; the historical
M6 run used PyTorch 2.11.0+cu128 with FP16 AMP. Bitwise reproduction is not claimed.

CPU inference times in the two CLI checks were approximately 94 and 135 seconds;
these are demonstration observations, not a controlled architecture benchmark.
The live Streamlit flow was also executed through Streamlit AppTest with the
real checkpoint and full labelled volume: prediction, four Dice metrics and
clearing stale results after a label-option change passed. Browser-based visual
inspection of the local server was unavailable; the browser and executor do not
share localhost access. Exported comparison images were inspected separately.

14 automated checks passed for missing inputs, mixed subject filenames,
geometry mismatch, invalid labels, label-independent inputs, no-label inference,
NIfTI export, checkpoint verification, safe new-run serialization and Streamlit
initial/error states. Full retraining of the new CLI was not performed.

`m6_training_history.csv` is a byte copy from the original Kaggle M6 epoch-20
checkpoint dataset. The figure script combines this original history with the
existing baseline history. Validation markers are only shown at recorded epochs;
the M6 history records validation at 15 and 20 only. Seven-model aggregate bars
use the existing transcribed summary CSV, not newly computed metrics.

`original_source_manifest.json` records hashes of eight recovered original Kaggle
notebooks. The original notebook files remain in the project backup. Public notebook cell-source
copies with outputs/metadata removed and the frozen M6 checkpoint are now available
in GitHub Releases; see ../../docs/RESOURCES_VI.md. MRI data remain at the original
BraTS distribution.

No training, model selection, threshold change or test-driven tuning was performed
during this packaging task.
