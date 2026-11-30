# Subject-Specific EEG Seizure Detection Using CNNs and Transformers

**Course:** EE 8950 — Fall 2026
**Framework:** PyTorch
**Task:** Binary EEG clip classification (ictal vs interictal)

## 1. Project overview

This project implements and evaluates three deep-learning approaches
for subject-specific EEG seizure detection:

1. A temporal Convolutional Neural Network (CNN) baseline.
2. A custom Transformer with learned positional embeddings.
3. A controlled Transformer ablation using sinusoidal positional
   encoding instead of learned positional embeddings.

The experiments cover four subjects and three architectures, giving
12 trained subject-model experiments.

The official held-out test set is used only for final evaluation.
Test data are not used for training, checkpoint selection,
preprocessing fitting, or threshold selection.

## 2. Subjects and dataset

The four included subjects are Dog 3, Patient 4, Patient 5, and
Patient 7. Their inclusion follows the instructor's written
clarification, which identifies these four subjects and permits
Patient 4.

The audited dataset contains 23,296 MAT files.

| Subject | Ictal | Interictal | Test | Channels | Samples/clip | Sampling rate |
|---|---:|---:|---:|---:|---:|---:|
| Dog 3 | 480 | 4,760 | 4,450 | 16 | 400 | 399.609756 Hz |
| Patient 4 | 20 | 190 | 543 | 72 | 5,000 | 5,000 Hz |
| Patient 5 | 135 | 2,610 | 2,986 | 64 | 5,000 | 5,000 Hz |
| Patient 7 | 282 | 3,239 | 3,601 | 36 | 5,000 | 5,000 Hz |
| **Total** | **917** | **10,799** | **11,580** | — | — | — |

All audited files passed the initial integrity checks, with zero
load failures. Subject-specific channel layouts and ordering are
preserved.

Dataset metadata are indexed in `data/interim/dataset_manifest.csv`.
The original EEG dataset is not included in this repository.

## 3. Data preparation and splitting

### Signal preprocessing

- Original channel counts and channel order are preserved.
- No filtering or resampling is applied.
- Each MAT file is treated as one full-clip sample.
- One full-clip window is used per file; no overlapping windows are
  generated.
- Per-channel population mean and standard deviation are fitted using
  training clips only.
- The fitted normalization parameters are reused for validation and
  official test clips.

### Candidate event grouping

Candidate ictal event boundaries are inferred from resets or
decreases in the latency sequence. These are metadata-derived
candidate groups, not independently verified clinical seizure events.

One complete candidate event per subject is held out for validation.
The remaining candidate event groups are used for training.

Interictal validation clips are selected deterministically using the
project split procedure and seed 42.

**Limitation:** Available metadata do not establish the original
recording identity for every interictal clip. Recording-level
independence between interictal training and validation samples
cannot therefore be guaranteed.

### Final train/validation counts

| Subject | Train ictal | Train interictal | Validation ictal | Validation interictal |
|---|---:|---:|---:|---:|
| Dog 3 | 440 | 3,808 | 40 | 952 |
| Patient 4 | 10 | 152 | 10 | 38 |
| Patient 5 | 90 | 2,088 | 45 | 522 |
| Patient 7 | 240 | 2,591 | 42 | 648 |

The official test set contains 11,580 clips. Its ground-truth labels
are kept locally and excluded from version control.


## 4. Model architectures

### CNN baseline

A temporal Conv1d network using convolutional blocks, batch
normalization, GELU activations, dropout, adaptive average pooling,
and a binary classification head.

### Custom Transformer

A temporal convolutional patch embedding followed by a custom
Transformer encoder using manually implemented multi-head
self-attention and learned positional embeddings.

### Controlled positional-encoding ablation

The ablation replaces learned positional embeddings with sinusoidal
positional encoding. The intended controlled factor is positional
encoding; the remaining model and training configuration are held
constant.

The Transformer attention and encoder components are implemented
directly rather than using PyTorch's built-in
`nn.MultiheadAttention`, `nn.Transformer`, or scaled dot-product
attention APIs.

## 5. Training and model selection

- Random seed: 42.
- Optimizer: AdamW.
- Loss: binary cross-entropy with logits and a positive-class weight
  calculated from training data.
- Batch size: 32.
- Maximum epochs: 50.
- Early-stopping patience: 10 epochs.
- CNN learning rate: 0.0005.
- Transformer learning rate: 0.0003.
- Weight decay: 0.0001.

The selected checkpoint is the epoch with the best validation AUROC.
Ties are resolved in favor of the earlier epoch.

Classification thresholds are selected using validation predictions
by maximizing validation F1. Ties are resolved by choosing the
threshold closest to 0.5, then the smaller threshold.

The selected checkpoint and threshold are frozen before official
test evaluation. Test results are not used to retune thresholds or
select models.

## 6. Official test evaluation

The official test evaluation covers 11,580 clips:

- Dog 3: 4,450
- Patient 4: 543
- Patient 5: 2,986
- Patient 7: 3,601

Reported metrics include AUROC, Average Precision (AP), accuracy,
precision, sensitivity, specificity, F1-score, and confusion-matrix
counts.

The source CSV column `auprc` stores the value returned by
`sklearn.metrics.average_precision_score`. It is therefore described
as Average Precision (AP) here.

### Official test results

| Subject | Architecture | AUROC | AP | Accuracy | Sensitivity | Specificity | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Dog 3 | CNN | 0.9825 | 0.9324 | 0.9620 | 0.5975 | 0.9980 | 0.7388 |
| Dog 3 | Transformer | 0.9718 | 0.8606 | 0.9733 | 0.8825 | 0.9822 | 0.8558 |
| Dog 3 | Ablation | 0.9811 | 0.9356 | 0.9780 | 0.7900 | 0.9965 | 0.8658 |
| Patient 4 | CNN | 0.5617 | 0.1311 | 0.8656 | 0.1800 | 0.9351 | 0.1978 |
| Patient 4 | Transformer | 0.5102 | 0.1513 | 0.8471 | 0.2000 | 0.9128 | 0.1942 |
| Patient 4 | Ablation | 0.4306 | 0.1358 | 0.8766 | 0.1400 | 0.9513 | 0.1728 |
| Patient 5 | CNN | 0.8879 | 0.6591 | 0.9280 | 0.6845 | 0.9425 | 0.5169 |
| Patient 5 | Transformer | 0.8485 | 0.1667 | 0.8155 | 0.8393 | 0.8141 | 0.3385 |
| Patient 5 | Ablation | 0.9073 | 0.2753 | 0.8865 | 0.7679 | 0.8935 | 0.4322 |
| Patient 7 | CNN | 0.9993 | 0.9959 | 0.8728 | 1.0000 | 0.8587 | 0.6112 |
| Patient 7 | Transformer | 0.9879 | 0.9060 | 0.2249 | 1.0000 | 0.1388 | 0.2051 |
| Patient 7 | Ablation | 0.9897 | 0.9666 | 0.3269 | 1.0000 | 0.2521 | 0.2290 |

Results vary substantially by subject and architecture. Patient 4 has
weak test discrimination across all three models. Patient 7 shows
why AUROC must be interpreted alongside threshold-dependent metrics:
the Transformer variants achieve high AUROC but produce many false
positives at their frozen validation thresholds.

Test thresholds were not adjusted after observing these results.


## 7. Important limitations

1. Candidate ictal events are inferred from latency metadata, not independently verified clinical seizure identities.
2. Interictal recording-level independence cannot be established from available provenance metadata.
3. Patient 4 has only 48 validation clips, including 10 ictal clips.
4. Validation and test performance differ substantially for some subject-model combinations. The cause is not established.
5. Evaluation is clip-level. Event-level sensitivity, false alarms per hour, detection delay, and clinical utility were not evaluated.
6. These experiments do not establish clinical validity or readiness for deployment.

## 8. Automated testing

The project test suite contains 284 passing tests. Run `pytest -q` from the repository root.

The `pytest.ini` configuration adds the project root to the Python import path.

## 9. Reproducibility and environment

Configuration files are stored in `configs/`, source code in `src/`, and automated tests in `tests/`.

Recorded development environment:
- Python 3.14.4
- PyTorch 2.14.1+cu130
- CUDA available
- NVIDIA RTX 3050 Laptop GPU, 6 GB
- NumPy 2.5.3
- SciPy 1.18.1
- Pandas 3.0.6
- Scikit-learn 1.9.1
- Matplotlib 3.11.2
- PyYAML 6.0.3

Install dependencies with `pip install -r requirements.txt`. Preserve a compatible CUDA-enabled PyTorch installation.

Official test labels, labeled test predictions, generated reports, raw EEG data, processed data, and model checkpoints are excluded from version control. Do not publish private labels or restricted dataset files.

## 10. Repository status

Core dataset auditing, split generation, model implementation, training, automated testing, official test inference, and metric calculation are complete.

The final Markdown, HTML, and PDF reports have been generated in `results/reports/`, with three official test-metric visualizations. Supporting documentation is available in `docs/`. Final PDF integrity verification and repository release checks remain pending.
