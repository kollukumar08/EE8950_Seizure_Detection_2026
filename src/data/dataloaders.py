"""Subject-specific PyTorch DataLoader construction."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import (
    EEGClipDataset,
    fit_subject_standardizer,
)


def _seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy independently in each DataLoader worker."""

    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _collate_eeg_batch(batch):
    """Stack model inputs while preserving optional metadata values."""

    signals = torch.stack(
        [sample["signal"] for sample in batch],
        dim=0,
    )

    labels = torch.stack(
        [sample["label"] for sample in batch],
        dim=0,
    )

    metadata = {
        key: [sample["metadata"][key] for sample in batch]
        for key in batch[0]["metadata"]
    }

    return {
        "signal": signals,
        "label": labels,
        "metadata": metadata,
    }


def build_subject_dataloaders(
    manifest,
    project_root,
    subject: str,
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool | None = None,
):
    """Build reproducible train and validation loaders for one subject."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if isinstance(num_workers, bool) or not isinstance(num_workers, int):
        raise TypeError("num_workers must be an integer.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if not 0 <= seed <= (2**63 - 2):
        raise ValueError("seed must be between 0 and 2**63 - 2.")

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    standardizer = fit_subject_standardizer(
        manifest=manifest,
        project_root=project_root,
        subject=subject,
    )

    train_dataset = EEGClipDataset(
        manifest, project_root, subject, "train", standardizer
    )

    validation_dataset = EEGClipDataset(
        manifest, project_root, subject, "validation", standardizer
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    validation_generator = torch.Generator()
    validation_generator.manual_seed(seed + 1)

    common_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": _seed_worker,
        "persistent_workers": num_workers > 0,
        "drop_last": False,
        "collate_fn": _collate_eeg_batch,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=train_generator,
        **common_options,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        generator=validation_generator,
        **common_options,
    )

    return train_loader, validation_loader, standardizer
