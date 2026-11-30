"""Atomic checkpoint saving and loading for EEG experiments."""

import os
import tempfile
from pathlib import Path

import numpy as np
import torch


def build_checkpoint(
    *,
    model,
    optimizer,
    epoch: int,
    best_val_auroc: float,
    threshold: float,
    subject: str,
    architecture: str,
    seed: int,
    model_config: dict,
    training_config: dict,
    pos_weight: float,
    standardizer,
) -> dict:
    """Build a self-contained checkpoint with training provenance."""

    if epoch < 1:
        raise ValueError("epoch must be at least 1.")

    if not subject or not architecture:
        raise ValueError("subject and architecture are required.")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    if not np.isfinite(best_val_auroc):
        raise ValueError("best_val_auroc must be finite.")

    if not np.isfinite(pos_weight) or pos_weight <= 0:
        raise ValueError("pos_weight must be finite and positive.")

    if not standardizer.fitted:
        raise ValueError("Cannot checkpoint an unfitted standardizer.")

    stats = standardizer.statistics()

    fingerprint = getattr(
        standardizer,
        "_fit_training_fingerprint",
        None,
    )
    fitted_subject = getattr(standardizer, "_fit_subject", None)

    if fitted_subject != subject or not fingerprint:
        raise ValueError(
            "Standardizer subject or training fingerprint is missing "
            "or does not match the checkpoint subject."
        )

    return {
        "format_version": 1,
        "epoch": int(epoch),
        "best_val_auroc": float(best_val_auroc),
        "threshold": float(threshold),
        "subject": str(subject),
        "architecture": str(architecture),
        "seed": int(seed),
        "model_config": model_config,
        "training_config": training_config,
        "pos_weight": float(pos_weight),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "normalizer": {
            "mean": torch.from_numpy(stats.mean.copy()),
            "scale": torch.from_numpy(stats.scale.copy()),
            "n_clips": int(stats.n_clips),
            "n_samples": int(stats.n_samples),
            "variance_epsilon": float(
                standardizer.variance_epsilon
            ),
            "fit_subject": str(fitted_subject),
            "training_fingerprint": str(fingerprint),
        },
    }


def save_checkpoint(checkpoint: dict, path: str | Path) -> Path:
    """Atomically save a checkpoint to the requested path."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            torch.save(checkpoint, temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, destination)

    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    return destination


def load_checkpoint(
    path: str | Path,
    map_location="cpu",
) -> dict:
    """Load a checkpoint containing trusted project-generated data."""

    source = Path(path)

    if not source.is_file():
        raise FileNotFoundError(source)

    checkpoint = torch.load(
        source,
        map_location=map_location,
        weights_only=True,
    )

    required = {
        "format_version",
        "epoch",
        "best_val_auroc",
        "threshold",
        "subject",
        "architecture",
        "seed",
        "model_config",
        "training_config",
        "pos_weight",
        "model_state_dict",
        "optimizer_state_dict",
        "normalizer",
    }

    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(
            f"Checkpoint is missing fields: {sorted(missing)}."
        )

    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format version.")

    return checkpoint
