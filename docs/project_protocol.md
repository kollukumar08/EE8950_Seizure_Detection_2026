# EE 8950 — Transformer-Based Subject-Specific Seizure Detection

**Project:** Fall 2026 Class Project  
**Framework:** PyTorch  
**Dataset:** Instructor-provided UPenn–Mayo seizure detection dataset  
**Status:** Data audit completed; experimental protocol partially pending

---

## 1. Project objective

Develop and evaluate subject-specific seizure detection models using EEG
signals. Compare a compact CNN baseline, a custom Transformer model, and
one controlled Transformer ablation for each approved subject.

The primary objective is to evaluate seizure detection performance on
the official held-out test data using the ground-truth labels provided
by the instructor through Canvas.

## 2. Dataset source and subjects

The dataset was obtained from the Google Drive archive provided by the
instructor. The official Kaggle test data are included in the dataset.

Subjects currently included:

- Dog 3
- Patient 4
- Patient 5
- Patient 7

### Subject-count clarification

The assignment PDF specifies exactly three subjects. The instructor's
written clarification identifies Dog 3 and Patients 4, 5, and 7, and
explicitly permits Patient 4.

This project currently prepares all four subjects based on that
clarification. The discrepancy with the PDF must be resolved or
documented before final submission.

### Dataset categories

Each subject's MAT files are classified into:

- Ictal: seizure-positive EEG clips.
- Interictal: non-seizure EEG clips.
- Test: official held-out Kaggle test clips.

The original MAT files are retained in `data/raw/` and must not be
modified.

## 3. Dataset audit

A complete audit was performed on 23,296 MAT files.

| Subject | Ictal | Interictal | Test | Total |
|---|---:|---:|---:|---:|
| Dog 3 | 480 | 4,760 | 4,450 | 9,690 |
| Patient 4 | 20 | 190 | 543 | 753 |
| Patient 5 | 135 | 2,610 | 2,986 | 5,731 |
| Patient 7 | 282 | 3,239 | 3,601 | 7,122 |
| **Total** | **917** | **10,799** | **11,580** | **23,296** |

All 23,296 files passed the completed audit:

- Expected signal dimensions.
- Numeric signal data.
- Finite signal values.
- Expected sampling frequency.
- Channel metadata availability.
- Correct channel count.
- Unique channel names.
- Consistent channel names and ordering within each subject.

The audit found zero failed files.

### Subject-specific signal properties

| Subject | Channels | Samples per clip | Sampling frequency |
|---|---:|---:|---:|
| Dog 3 | 16 | 400 | 399.609756 Hz |
| Patient 4 | 72 | 5,000 | 5,000 Hz |
| Patient 5 | 64 | 5,000 | 5,000 Hz |
| Patient 7 | 36 | 5,000 | 5,000 Hz |

Each clip represents approximately one second of EEG.

The subject-specific channel layouts will be preserved. Channels will not
be artificially forced into a common channel count.

## 4. Dataset manifest

A metadata manifest has been generated at:

`data/interim/dataset_manifest.csv`

It contains 23,296 rows and records:

- Subject.
- Category.
- Segment identifier.
- Relative source-file path.
- Sampling frequency.
- Channel count.
- Number of samples.
- Signal data type.
- Channel names.
- Ictal latency, when available.

Manifest integrity checks confirmed:

- 23,296 rows.
- No duplicate file paths.
- No missing source paths.
- No missing subject labels.
- No missing category labels.

The manifest is an index of the original files, not a replacement for
the source dataset.

## 5. Ictal event grouping

Ictal files contain latency metadata. Candidate event boundaries are
identified by decreases or resets in the latency sequence.

The current candidate grouping is:

| Subject | Candidate events | Clips per candidate event |
|---|---:|---|
| Dog 3 | 12 | 40 each |
| Patient 4 | 2 | 10 each |
| Patient 5 | 3 | 45 each |
| Patient 7 | 3 | 120, 120, 42 |

These boundaries are inferred from latency resets. They are candidate
event groups, not independently verified clinical seizure identities.

Entire candidate events must remain together in one split. Individual
clips from the same candidate event must never be distributed between
training and validation.

### Interictal grouping limitation

Interictal files do not contain latency metadata. Their segment numbers
must not be interpreted as chronological timestamps or proof of
recording independence.

The available MAT metadata do not currently establish the original
recording identity or acquisition block for every interictal clip.

Therefore, recording-level independence of interictal samples cannot
currently be guaranteed. This limitation must be disclosed in the
final report unless additional provenance information is recovered.

## 6. Training and validation protocol

The instructor specified the following protocol:

1. Select one complete seizure event from the labeled training data
   for validation.
2. Use the remaining seizure event(s) for training.
3. Use the official Kaggle test data and instructor-provided ground-truth
   labels for final evaluation.
4. Do not create an additional local test split from the training data.

The exact candidate event selected for validation must be recorded in a
reproducible split manifest.

Validation must also contain interictal negative examples. The method
for selecting validation interictal clips, including the random seed
and selection procedure, must be documented before model training.

### Important subject-specific limitations

- Patient 4 has only two candidate ictal events. Holding one out leaves
  only one candidate event for training.
- Patient 7's third candidate event contains 42 clips, while its first
  two contain 120 clips each.

These limitations must be considered when interpreting performance.

## 7. Official test protocol

The files classified as `test` are reserved for final evaluation.

The instructor stated that official Kaggle test ground-truth labels are
available on Canvas.

At the time this protocol was created, the Canvas label files had not
yet been downloaded into `data/ground_truth/`.

Consequently:

- Test labels must not be generated from filenames.
- Test labels must not be inferred from signal characteristics.
- Test performance must not be reported before the official labels
  are obtained and their mapping to test files is verified.
- Test data must not be used for training, checkpoint selection,
  preprocessing fitting, threshold selection, or hyperparameter tuning.

## 8. Preprocessing requirements

Preprocessing decisions must be documented and applied consistently.

Requirements:

- Preserve subject-specific channel information.
- Verify signal orientation and dimensions.
- Document filtering and resampling decisions.
- Apply anti-alias filtering before any downsampling.
- Fit learned normalization parameters using training data only.
- Apply the same fitted parameters to validation and test data.
- Do not use validation or test data to fit transformations.
- Keep preprocessing deterministic for validation and test evaluation.
- Perform splitting before creating overlapping windows, if windowing
  is introduced.

No final filtering, resampling, normalization, or windowing configuration
has been approved yet.

## 9. Model experiments

Three model types are planned for each approved subject:

### Run A — CNN baseline

A compact temporal CNN using PyTorch Conv1d layers.

### Run B — Main Transformer

A custom Transformer implementation using manually implemented
multi-head self-attention and encoder components.

The implementation must not use:

- `nn.MultiheadAttention`
- `nn.Transformer`
- Prebuilt Transformer encoder blocks
- Scaled dot-product attention APIs

Basic PyTorch layers such as Linear, LayerNorm, Dropout, and Conv1d
are permitted.

### Run C — Controlled Transformer ablation

One controlled architectural or training modification to the main
Transformer.

The ablation hypothesis must be written before the experiment.
Only the selected factor should change. Other settings, data splits,
and evaluation procedures must remain fixed.

### Experiment count

If all four subjects are approved:

- 4 CNN runs.
- 4 Transformer runs.
- 4 ablation runs.
- 12 total subject-model experiments.

## 10. Model validation and checkpoint selection

- Use validation AUROC as the primary checkpoint-selection metric.
- Resolve tied validation AUROC values by selecting the earlier epoch.
- Record the selected checkpoint epoch.
- Select the classification threshold using validation data only,
  or use a predeclared threshold of 0.5.
- Record the threshold-selection method and tie-breaking rule.
- Freeze the selected checkpoint and threshold before test evaluation.

No test metric may influence model selection.

## 11. Evaluation metrics

The primary final metric is test AUROC.

Additional metrics:

- Average precision (non-interpolated PR-AUC).
- Sensitivity.
- Specificity.
- Binary F1 score at the frozen threshold.
- Test-set positive-class prevalence.

Average precision must be computed using continuous prediction scores
and ictal as the positive class.

The no-skill reference for the precision-recall curve is the positive
class prevalence of the evaluated test set.

Undefined metrics must be reported as undefined rather than silently
replaced with misleading values.

Report validation metrics separately from final test metrics.

## 12. Reproducibility and leakage prevention

The project must:

- Record random seeds.
- Save exact train and validation manifests.
- Keep candidate seizure events intact across splits.
- Prevent overlapping windows from crossing split boundaries.
- Fit learned transformations on training data only.
- Save model configurations and experiment logs.
- Record parameter counts and training duration.
- Save validation-selected checkpoints.
- Save final test predictions and associated labels.
- Record software versions and execution environment.

Interictal recording-level independence remains an acknowledged
limitation unless source recording provenance is established.

## 13. Reporting requirements

The final report should include:

- Dataset description and subject-specific properties.
- Data audit results.
- Preprocessing and windowing methodology.
- Candidate event grouping and split methodology.
- Leakage-prevention checks and limitations.
- CNN, Transformer, and ablation architectures.
- Training configuration and checkpoint selection.
- Validation and final test results.
- ROC and precision-recall curves.
- Subject-wise model comparisons.
- Ablation analysis.
- Attention visualizations where meaningful.
- False-positive and false-negative analysis where possible.
- Limitations and unsuccessful or inconclusive experiments.
- Reproducibility instructions.

## 14. Pending decisions and tasks

The following items are not yet complete:

- [ ] Resolve the assignment's three-subject requirement against the
      instructor's four-subject clarification.
- [ ] Download the official Canvas test ground-truth labels.
- [ ] Verify the mapping between official labels and test files.
- [ ] Recover additional source recording provenance if available.
- [ ] Finalize the interictal train/validation selection procedure.
- [ ] Finalize filtering, resampling, normalization, and windowing.
- [ ] Select and document the controlled Transformer ablation.
- [ ] Implement and test the data pipeline.
- [ ] Implement and test all three model types.
- [ ] Run experiments and evaluate the official test set.
- [ ] Complete the final report and reproducibility package.

---

**Protocol status:** Preliminary. Experimental implementation and
evaluation must follow the confirmed instructor requirements and
documented split decisions.
