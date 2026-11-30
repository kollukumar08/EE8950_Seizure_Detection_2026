# Experiment Log

## Experiment design
Four subjects were evaluated using three architectures each: temporal CNN, custom Transformer with learned positional embeddings, and a controlled Transformer ablation with sinusoidal positional encoding. Total: 12 subject-model experiments.

## Training configuration
- Seed: 42
- Optimizer: AdamW
- Loss: binary cross-entropy with logits and training-derived positive-class weight
- Batch size: 32
- Maximum epochs: 50; early-stopping patience: 10
- CNN learning rate: 0.0005
- Transformer learning rate: 0.0003
- Weight decay: 0.0001
- Checkpoint selection: best validation AUROC; earlier epoch wins ties
- Threshold selection: maximum validation F1; ties resolved by closest to 0.5, then smaller threshold

The test set was not used for training, checkpoint selection, preprocessing fitting, or threshold selection. Frozen validation thresholds were used for official test evaluation.

## Official test results
The table below is generated from `results/test_evaluation/official_test_metrics.csv`. AP means Average Precision, calculated using `sklearn.metrics.average_precision_score`.

| subject | experiment | n_test | auroc | auprc | accuracy | precision | recall | specificity | f1 | threshold | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dog_3 | ablation | 4450 | 0.9811 | 0.9356 | 0.9780 | 0.9576 | 0.7900 | 0.9965 | 0.8658 | 0.9534 | 4036 | 14 | 84 | 316 |
| Patient_4 | ablation | 543 | 0.4306 | 0.1358 | 0.8766 | 0.2258 | 0.1400 | 0.9513 | 0.1728 | 0.5168 | 469 | 24 | 43 | 7 |
| Patient_5 | ablation | 2986 | 0.9073 | 0.2753 | 0.8865 | 0.3007 | 0.7679 | 0.8935 | 0.4322 | 0.2866 | 2518 | 300 | 39 | 129 |
| Patient_7 | ablation | 3601 | 0.9897 | 0.9666 | 0.3269 | 0.1293 | 1.0000 | 0.2521 | 0.2290 | 0.0226 | 817 | 2424 | 0 | 360 |
| Dog_3 | cnn | 4450 | 0.9825 | 0.9324 | 0.9620 | 0.9676 | 0.5975 | 0.9980 | 0.7388 | 0.9546 | 4042 | 8 | 161 | 239 |
| Patient_4 | cnn | 543 | 0.5617 | 0.1311 | 0.8656 | 0.2195 | 0.1800 | 0.9351 | 0.1978 | 0.5543 | 461 | 32 | 41 | 9 |
| Patient_5 | cnn | 2986 | 0.8879 | 0.6591 | 0.9280 | 0.4152 | 0.6845 | 0.9425 | 0.5169 | 0.7702 | 2656 | 162 | 53 | 115 |
| Patient_7 | cnn | 3601 | 0.9993 | 0.9959 | 0.8728 | 0.4401 | 1.0000 | 0.8587 | 0.6112 | 0.0018 | 2783 | 458 | 0 | 360 |
| Dog_3 | transformer | 4450 | 0.9718 | 0.8606 | 0.9733 | 0.8306 | 0.8825 | 0.9822 | 0.8558 | 0.2997 | 3978 | 72 | 47 | 353 |
| Patient_4 | transformer | 543 | 0.5102 | 0.1513 | 0.8471 | 0.1887 | 0.2000 | 0.9128 | 0.1942 | 0.2480 | 450 | 43 | 40 | 10 |
| Patient_5 | transformer | 2986 | 0.8485 | 0.1667 | 0.8155 | 0.2120 | 0.8393 | 0.8141 | 0.3385 | 0.1613 | 2294 | 524 | 27 | 141 |
| Patient_7 | transformer | 3601 | 0.9879 | 0.9060 | 0.2249 | 0.1142 | 1.0000 | 0.1388 | 0.2051 | 0.0289 | 450 | 2791 | 0 | 360 |

## Interpretation
- Dog_3: the sinusoidal ablation achieved the strongest F1 (approximately 0.8658).
- Patient_4: all models showed weak test discrimination; accuracy alone is misleading under class imbalance.
- Patient_5: CNN achieved the strongest F1 (approximately 0.5169); the learned Transformer had higher sensitivity but lower precision.
- Patient_7: CNN had the strongest threshold-dependent balance. Transformer variants produced many false positives at their frozen validation thresholds despite high AUROC.

## Reproducibility and limitations
All 284 automated tests passed with `pytest -q`. Training-time JSON files are empty, so elapsed training duration is not reported. Candidate event groups are metadata-derived and not clinically verified. Interictal recording-level independence cannot be established. Results are clip-level and do not establish event-level sensitivity, false alarms per hour, detection delay, or clinical readiness.
