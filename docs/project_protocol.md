# Project Protocol — Final Experimental Record

## 1. Objective
Develop and evaluate subject-specific EEG clip classifiers using a CNN baseline, a custom Transformer, and a controlled positional-encoding ablation.

## 2. Subjects and instructor clarification
Four subjects were included: Dog_3, Patient_4, Patient_5 and Patient_7. This follows the instructor's written clarification identifying these four subjects and permitting Patient_4.

## 3. Dataset audit
The audited manifest contains 23,296 MAT files with zero initial load failures. Subject channel counts, clip lengths and sampling rates are recorded in `docs/data_dictionary.md`. Raw EEG data are excluded from version control.

## 4. Event grouping and split design
Candidate ictal event boundaries are inferred from resets or decreases in latency metadata. These are candidate groups, not independently verified clinical seizure events. One complete candidate event per subject is held out for validation; remaining candidate event groups are used for training. Interictal validation clips are selected deterministically using seed 42.

Original recording identity is not available for every interictal clip. Therefore, recording-level independence between interictal training and validation data cannot be guaranteed.

## 5. Signal preprocessing
Each MAT file is treated as one full-clip sample. No filtering or resampling is applied. Original channel order is preserved. Per-channel population mean and standard deviation are fitted using training clips only and reused unchanged for validation and test data. No overlapping windows are created.

## 6. Models
1. Temporal Conv1d CNN baseline.
2. Custom Transformer with temporal convolutional patch embedding and learned positional embeddings.
3. Controlled ablation replacing learned positional embeddings with sinusoidal positional encoding.

The attention and encoder components are manually implemented.

## 7. Training
Seed 42; AdamW; binary cross-entropy with logits; training-derived positive-class weight; batch size 32; maximum 50 epochs; early-stopping patience 10; CNN learning rate 0.0005; Transformer learning rate 0.0003; weight decay 0.0001.

## 8. Model selection and threshold
Checkpoint selection uses validation AUROC, with earlier epoch winning ties. Threshold selection maximizes validation F1; ties are resolved by choosing the threshold closest to 0.5, then the smaller threshold. The selected checkpoint and threshold are frozen before test evaluation.

## 9. Official test evaluation
Official test inference covers 11,580 clips: Dog_3 4,450; Patient_4 543; Patient_5 2,986; Patient_7 3,601. The official answer-key mapping was audited against test filenames: all 11,580 rows matched, with no duplicate or unmatched mappings. Answer-key `seizure=-1` maps to interictal (0), and `seizure=+1` maps to ictal (1). The `early` field is unused.

Test labels are not used for training, preprocessing fitting, checkpoint selection, threshold selection or tuning. Reported metrics include AUROC, Average Precision (AP), accuracy, precision, sensitivity, specificity, F1 and confusion-matrix counts.

## 10. Validation and software tests
All 12 checkpoint selections were checked against their epoch logs and validation metrics. Saved validation label arrays matched manifest label order. The automated test suite passed: 284 tests using `pytest -q`.

## 11. Limitations
- Candidate ictal events are metadata-derived, not clinically verified.
- Recording-level independence of interictal clips cannot be guaranteed.
- Patient_4 validation contains only 48 clips, including 10 ictal clips.
- Validation and test performance differ substantially for some subject-model pairs; the cause is not established.
- Evaluation is clip-level; event-level sensitivity, false alarms/hour, detection delay and clinical utility are not measured.
- These results do not establish clinical validity or deployment readiness.

## 12. Privacy and release
Raw EEG, processed data, official labels, labeled test predictions and model checkpoints are not intended for public version control. Generated reports are kept local unless publication is explicitly approved. See `docs/data_dictionary.md` and `docs/experiment_log.md` for supporting documentation.
