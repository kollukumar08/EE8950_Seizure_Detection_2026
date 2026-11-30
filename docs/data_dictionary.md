# Data Dictionary

## Dataset overview
The audited dataset contains 23,296 MAT files across Dog_3, Patient_4, Patient_5 and Patient_7. Raw EEG data are not included in this repository.

| Subject | Ictal | Interictal | Test | Channels | Samples | Sampling rate |
|---|---:|---:|---:|---:|---:|---:|
| Dog_3 | 480 | 4,760 | 4,450 | 16 | 400 | 399.609756 Hz |
| Patient_4 | 20 | 190 | 543 | 72 | 5,000 | 5,000 Hz |
| Patient_5 | 135 | 2,610 | 2,986 | 64 | 5,000 | 5,000 Hz |
| Patient_7 | 282 | 3,239 | 3,601 | 36 | 5,000 | 5,000 Hz |

## Dataset files
- `data/interim/dataset_manifest.csv`: audited file inventory and metadata.
- `data/splits/`: subject-specific training and validation split manifests.
- `data/ground_truth/`: official test labels; private and excluded from version control.
- `data/raw/`: original EEG dataset; excluded from version control.

## Signal preparation
Each MAT file is one full-clip sample. Channel order and channel count are preserved. No filtering or resampling is applied. Per-channel population mean and standard deviation are fitted on training clips only and reused for validation and test data.

## Labels
Binary target: interictal = 0; ictal = 1. In the official answer key, `seizure=-1` maps to 0 and `seizure=+1` maps to 1. The `early` field is not used.

## Prediction and metric fields
- `subject`: subject identifier.
- `experiment`: model experiment (`cnn`, `transformer`, `ablation`).
- `architecture`: model architecture.
- `clip`: clip filename.
- `relative_path`: manifest-relative clip path.
- `threshold`: frozen validation-selected classification threshold.
- `logit`: model output before sigmoid.
- `probability`: sigmoid-transformed model output.
- `auroc`: area under ROC curve.
- `auprc`: source CSV field containing `average_precision_score`; report as Average Precision (AP).
- `accuracy`, `precision`, `recall`, `specificity`, `f1`: classification metrics.
- `tn`, `fp`, `fn`, `tp`: confusion-matrix counts.

## Important caveats
Candidate ictal event groups are inferred from latency metadata, not clinically verified event identities. Recording-level independence of interictal clips cannot be guaranteed because original recording provenance is unavailable. Evaluation is clip-level, not event-level.
