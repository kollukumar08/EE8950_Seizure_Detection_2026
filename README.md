# Transformer-Based Subject-Specific Seizure Detection

**Course:** EE 8950  
**Term:** Fall 2026  
**Framework:** PyTorch

## 1. Project objective

Develop and evaluate subject-specific EEG seizure detection models
using a CNN baseline, a custom Transformer, and one controlled
Transformer ablation.

## 2. Subjects

The current project plan includes:

- Dog 3
- Patient 4
- Patient 5
- Patient 7

The assignment PDF specifies three subjects, while the instructor's
clarification appears to identify all four. This discrepancy must be
resolved or explicitly documented in the final submission.

## 3. Dataset

The project uses the instructor-provided dataset.

| Subject | Channels | Samples per clip | Sampling rate |
|---|---:|---:|---:|
| Dog 3 | 16 | 400 | 399.609756 Hz |
| Patient 4 | 72 | 5000 | 5000 Hz |
| Patient 5 | 64 | 5000 | 5000 Hz |
| Patient 7 | 36 | 5000 | 5000 Hz |

All audited MAT files passed the initial data-integrity checks.

Dataset manifest:

`data/interim/dataset_manifest.csv`

The dataset itself is not included in the final submission archive.

## 4. Experimental protocol

For each subject, the planned experiments are:

1. CNN baseline
2. Custom Transformer
3. Controlled Transformer ablation

The instructor's clarification specifies:

- Train using labeled training clips.
- Hold out one complete candidate seizure event for validation.
- Use the remaining candidate event(s) for training.
- Evaluate on the official Kaggle test clips using the ground-truth
  labels provided on Canvas.
- Do not create an additional test split from training data.

Official test labels have not yet been added to `data/ground_truth`.
Final test evaluation must wait until those labels are obtained and
their file mapping is verified.

## 5. Evaluation

Primary metric: test AUROC.

Additional metrics:

- Average precision (PR-AUC)
- Sensitivity
- Specificity
- F1-score

Model selection and threshold selection must use validation data only.
The official test set must not be used for training or model selection.

## 6. Environment

Verified environment:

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

Install the remaining project dependencies using:

`pip install -r requirements.txt`

Preserve the existing CUDA-enabled PyTorch installation. Do not
reinstall PyTorch from an unspecified package index.

## 7. Project status

This repository is under development.

Completed:
- Initial project structure
- Dataset audit
- Dataset manifest
- Candidate ictal event identification
- Initial experiment configurations

Pending:
- Resolve subject-count discrepancy
- Finalize preprocessing
- Finalize interictal validation selection
- Implement and test data pipeline
- Implement CNN and custom Transformer
- Run experiments and evaluate results
- Obtain official test ground-truth labels
- Prepare final report and reproducible submission archive

## 8. Reproducibility

Configuration files are stored in `configs/`.
Dataset split manifests, experiment configurations, logs, predictions,
and evaluation results will be retained under the project directories.

Never include the original EEG dataset or virtual environments in
the final submission archive.
