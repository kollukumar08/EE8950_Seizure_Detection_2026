
"""Training and validation engine for subject-specific EEG experiments."""

from __future__ import annotations

import csv
import json
import math
import numbers
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.training.checkpoint import (
    build_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from src.training.metrics import calculate_binary_metrics
from src.utils.reproducibility import set_global_seed


def calculate_training_pos_weight(train_loader) -> float:
    """Calculate negative/positive class ratio from training records only."""

    records = train_loader.dataset.records

    if "category" not in records.columns:
        raise ValueError("Training records must contain category.")

    counts = records["category"].value_counts()
    positives = int(counts.get("ictal", 0))
    negatives = int(counts.get("interictal", 0))

    if positives <= 0 or negatives <= 0:
        raise ValueError(
            "Training split must contain both ictal and interictal clips."
        )

    return negatives / positives


def select_validation_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    """Select the threshold maximizing validation F1.

    Candidate thresholds are 0.0, every unique predicted probability,
    and 1.0. Predictions use probability >= threshold.

    Ties are resolved by choosing the threshold closest to 0.5,
    then the smaller threshold.
    """

    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

    if labels.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("Labels and probabilities must be one-dimensional.")

    if labels.size == 0 or labels.size != probabilities.size:
        raise ValueError(
            "Labels and probabilities must be non-empty and equal in length."
        )

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only binary values 0 and 1.")

    if not np.issubdtype(probabilities.dtype, np.number):
        raise TypeError("Probabilities must be numeric.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities must contain only finite values.")

    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("Probabilities must be between 0 and 1.")

    labels = labels.astype(np.int64, copy=False)

    sorted_indices = np.argsort(probabilities, kind="stable")
    sorted_probabilities = probabilities[sorted_indices]
    sorted_labels = labels[sorted_indices]

    cumulative_positives = np.concatenate(
        ([0], np.cumsum(sorted_labels, dtype=np.int64))
    )

    total_positives = int(cumulative_positives[-1])
    total_samples = int(labels.size)

    candidates = np.unique(
        np.concatenate(([0.0], probabilities, [1.0]))
    )

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in candidates:
        first_positive_index = np.searchsorted(
            sorted_probabilities,
            threshold,
            side="left",
        )

        true_positives = (
            total_positives
            - int(cumulative_positives[first_positive_index])
        )

        predicted_positives = total_samples - first_positive_index

        false_positives = predicted_positives - true_positives
        false_negatives = total_positives - true_positives

        denominator = (
            2 * true_positives
            + false_positives
            + false_negatives
        )

        current_f1 = (
            2.0 * true_positives / denominator
            if denominator > 0
            else 0.0
        )

        threshold = float(threshold)

        if current_f1 > best_f1 + 1e-12:
            best_f1 = current_f1
            best_threshold = threshold

        elif math.isclose(
            current_f1,
            best_f1,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            current_distance = abs(threshold - 0.5)
            best_distance = abs(best_threshold - 0.5)

            if current_distance < best_distance:
                best_threshold = threshold

            elif math.isclose(
                current_distance,
                best_distance,
                rel_tol=0.0,
                abs_tol=1e-12,
            ) and threshold < best_threshold:
                best_threshold = threshold

    return best_threshold


def _validate_batch(signals, labels, logits=None):
    """Validate EEG signals, binary labels and optional model outputs."""

    if signals.ndim != 3:
        raise ValueError(
            f"Signals must have shape [B, C, T], got {tuple(signals.shape)}."
        )

    if labels.ndim != 1:
        raise ValueError(
            f"Labels must have shape [B], got {tuple(labels.shape)}."
        )

    if signals.size(0) != labels.size(0):
        raise ValueError("Signal and label batch sizes do not match.")

    if signals.size(0) == 0:
        raise ValueError("Empty batches are not supported.")

    if not torch.isfinite(signals).all():
        raise FloatingPointError("Input signals contain non-finite values.")

    if not torch.isfinite(labels).all():
        raise FloatingPointError("Labels contain non-finite values.")

    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("Labels must contain only binary values 0 and 1.")

    if logits is not None:
        if logits.shape != labels.shape:
            raise ValueError(
                f"Logit shape {tuple(logits.shape)} does not match "
                f"label shape {tuple(labels.shape)}."
            )

        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                "Model outputs contain non-finite logits."
            )


def _run_training_epoch(model, loader, optimizer, criterion, device):
    """Perform one training epoch."""

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        signals = batch["signal"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        _validate_batch(signals, labels)

        optimizer.zero_grad(set_to_none=True)

        logits = model(signals)

        _validate_batch(signals, labels, logits)

        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss became non-finite.")

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.detach().item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training loader produced no batches.")

    return total_loss / total_samples


def _run_validation_epoch(model, loader, criterion, device):
    """Evaluate validation data without gradient tracking."""

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_logits = []

    with torch.inference_mode():
        for batch in loader:
            signals = batch["signal"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            _validate_batch(signals, labels)

            logits = model(signals)

            _validate_batch(signals, labels, logits)

            loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Validation loss became non-finite."
                )

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.append(labels.cpu().numpy())
            all_logits.append(logits.cpu().numpy())

    if total_samples == 0:
        raise ValueError("Validation loader produced no batches.")

    labels = np.concatenate(all_labels).astype(np.int64)
    logits = np.concatenate(all_logits).astype(np.float64)

    if not np.isfinite(logits).all():
        raise FloatingPointError(
            "Validation logits contain non-finite values."
        )

    probabilities = 1.0 / (
        1.0 + np.exp(-np.clip(logits, -709, 709))
    )

    return (
        total_loss / total_samples,
        labels,
        logits,
        probabilities,
    )


def _validate_loader_pair(train_loader, validation_loader, subject):
    """Check that the loaders belong to the requested subject and splits."""

    train_dataset = train_loader.dataset
    validation_dataset = validation_loader.dataset

    if getattr(train_dataset, "subject", None) != subject:
        raise ValueError("Training dataset subject does not match subject.")

    if getattr(validation_dataset, "subject", None) != subject:
        raise ValueError("Validation dataset subject does not match subject.")

    if getattr(train_dataset, "split", None) != "train":
        raise ValueError("Training loader must use the train split.")

    if getattr(validation_dataset, "split", None) != "validation":
        raise ValueError("Validation loader must use the validation split.")

    train_standardizer = getattr(train_dataset, "standardizer", None)
    validation_standardizer = getattr(
        validation_dataset,
        "standardizer",
        None,
    )

    if train_standardizer is None or validation_standardizer is None:
        raise ValueError("Both datasets must have a fitted standardizer.")

    if train_standardizer is not validation_standardizer:
        raise ValueError(
            "Training and validation must share the same standardizer."
        )

    if getattr(train_standardizer, "_fit_subject", None) != subject:
        raise ValueError("Standardizer subject does not match experiment.")

    train_fingerprint = getattr(
        train_standardizer,
        "_fit_training_fingerprint",
        None,
    )

    if not isinstance(train_fingerprint, str) or not train_fingerprint:
        raise ValueError("Standardizer training fingerprint is missing.")


def _write_epoch_metrics(rows, path):
    """Write all epoch metrics to CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_validation_predictions(labels, logits, probabilities, path):
    """Save validation predictions for reproducible analysis."""

    path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        path,
        labels=labels,
        logits=logits,
        probabilities=probabilities,
    )


def _validate_training_configuration(model_config, training_config):
    """Validate training configuration before creating an optimizer."""

    if not isinstance(model_config, dict):
        raise TypeError("model_config must be a dictionary.")

    if not isinstance(training_config, dict):
        raise TypeError("training_config must be a dictionary.")

    required_keys = ("epochs", "learning_rate", "weight_decay")

    for key in required_keys:
        if key not in training_config:
            raise ValueError(
                f"Missing required training configuration key: {key}"
            )

    epochs_value = training_config["epochs"]

    if (
        isinstance(epochs_value, bool)
        or not isinstance(epochs_value, numbers.Integral)
    ):
        raise TypeError("epochs must be a positive integer.")

    epochs = int(epochs_value)

    if epochs < 1:
        raise ValueError("epochs must be positive.")

    learning_rate_value = training_config["learning_rate"]
    weight_decay_value = training_config["weight_decay"]

    for name, value in (
        ("learning_rate", learning_rate_value),
        ("weight_decay", weight_decay_value),
    ):
        if isinstance(value, bool) or not isinstance(
            value,
            numbers.Real,
        ):
            raise TypeError(f"{name} must be numeric.")

        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")

    learning_rate = float(learning_rate_value)
    weight_decay = float(weight_decay_value)

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative.")

    early_stopping = training_config.get("early_stopping", {})

    if not isinstance(early_stopping, dict):
        raise TypeError("early_stopping configuration must be a dictionary.")

    patience_value = early_stopping.get("patience", 10)

    if (
        isinstance(patience_value, bool)
        or not isinstance(patience_value, numbers.Integral)
    ):
        raise TypeError("Early stopping patience must be an integer.")

    patience = int(patience_value)

    if patience < 1:
        raise ValueError("Early stopping patience must be positive.")

    enabled_value = early_stopping.get("enabled", True)

    if not isinstance(enabled_value, bool):
        raise TypeError("Early stopping enabled must be a boolean.")

    return epochs, learning_rate, weight_decay, patience, enabled_value


def train_model(
    *,
    model: nn.Module,
    train_loader,
    validation_loader,
    standardizer,
    subject: str,
    architecture: str,
    model_config: dict,
    training_config: dict,
    seed: int = 42,
    device: str | torch.device | None = None,
    output_dir: str | Path = "experiments",
) -> dict:
    """Train one subject-specific model and save its best checkpoint.

    This function accepts only training and validation loaders. It has
    no test-loader argument and cannot evaluate test data.
    """

    if architecture not in {"cnn", "transformer"}:
        raise ValueError("architecture must be 'cnn' or 'transformer'.")

    if not isinstance(subject, str) or not subject.strip():
        raise ValueError("subject is required.")

    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise TypeError("seed must be an integer.")

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch nn.Module.")

    (
        epochs,
        learning_rate,
        weight_decay,
        patience,
        early_stopping_enabled,
    ) = _validate_training_configuration(
        model_config,
        training_config,
    )

    set_global_seed(int(seed), deterministic=True)

    _validate_loader_pair(train_loader, validation_loader, subject)

    if standardizer is not train_loader.dataset.standardizer:
        raise ValueError("Supplied standardizer does not match loaders.")

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA devices are supported.")

    model = model.to(device)

    pos_weight_value = calculate_training_pos_weight(train_loader)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [pos_weight_value],
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    experiment_dir = Path(output_dir) / subject / architecture
    experiment_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = experiment_dir / "best_checkpoint.pt"
    metrics_path = experiment_dir / "epoch_metrics.csv"
    predictions_path = experiment_dir / "validation_predictions.npz"
    config_path = experiment_dir / "experiment_config.json"
    timing_path = experiment_dir / "training_time.json"

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "subject": subject,
                "architecture": architecture,
                "seed": int(seed),
                "model_config": model_config,
                "training_config": training_config,
            },
            file,
            indent=2,
            allow_nan=False,
        )

    history = []

    best_auroc = -float("inf")
    best_epoch = None
    best_threshold = 0.5

    epochs_without_improvement = 0

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = _run_training_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        (
            validation_loss,
            labels,
            logits,
            probabilities,
        ) = _run_validation_epoch(
            model,
            validation_loader,
            criterion,
            device,
        )

        if np.unique(labels).size != 2:
            raise ValueError(
                "Validation data must contain both classes for AUROC "
                "checkpoint selection."
            )

        threshold = select_validation_threshold(
            labels,
            probabilities,
        )

        metrics = calculate_binary_metrics(
            labels,
            probabilities,
            threshold=threshold,
        )

        current_auroc = metrics["auroc"]

        if not math.isfinite(current_auroc):
            raise FloatingPointError(
                "Validation AUROC is non-finite."
            )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            **{
                f"validation_{key}": value
                for key, value in metrics.items()
            },
        }

        history.append(row)
        _write_epoch_metrics(history, metrics_path)

        # Strict improvement retains the earliest epoch on AUROC ties.
        if current_auroc > best_auroc:
            best_auroc = current_auroc
            best_epoch = epoch
            best_threshold = threshold
            epochs_without_improvement = 0

            checkpoint = build_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_auroc=best_auroc,
                threshold=best_threshold,
                subject=subject,
                architecture=architecture,
                seed=int(seed),
                model_config=model_config,
                training_config=training_config,
                pos_weight=pos_weight_value,
                standardizer=standardizer,
            )

            save_checkpoint(checkpoint, checkpoint_path)

            _write_validation_predictions(
                labels,
                logits,
                probabilities,
                predictions_path,
            )

        else:
            epochs_without_improvement += 1

        if (
            early_stopping_enabled
            and epochs_without_improvement >= patience
        ):
            break

    if best_epoch is None or not checkpoint_path.exists():
        raise RuntimeError(
            "Training completed without producing a valid best checkpoint."
        )

    # Restore the best validation-AUROC model, not the final epoch model.
    best_checkpoint = load_checkpoint(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.eval()

    elapsed_seconds = time.perf_counter() - start_time

    with timing_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "training_seconds": elapsed_seconds,
                "completed_epochs": len(history),
                "best_epoch": best_epoch,
                "best_validation_auroc": best_auroc,
                "best_threshold": best_threshold,
                "device": str(device),
            },
            file,
            indent=2,
            allow_nan=False,
        )

    return {
        "subject": subject,
        "architecture": architecture,
        "best_epoch": best_epoch,
        "best_validation_auroc": best_auroc,
        "best_threshold": best_threshold,
        "pos_weight": pos_weight_value,
        "completed_epochs": len(history),
        "training_seconds": elapsed_seconds,
        "checkpoint_path": str(checkpoint_path),
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path),
        "device": str(device),
        "model": model,
    }
