"""Official EEG test inference.

This script deliberately does not read the official answer key.
It loads existing checkpoints and their saved training normalizers,
then writes clip-level logits and probabilities.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.mat_loader import load_eeg_mat
from src.models.cnn import CNNClassifier
from src.models.transformer import EEGTransformerClassifier
from src.training.checkpoint import load_checkpoint


ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = ["Dog_3", "Patient_4", "Patient_5", "Patient_7"]

EXPERIMENTS = {
    "cnn": "cnn",
    "transformer": "transformer",
    "ablation": "transformer",
}

REQUIRED_COLUMNS = {
    "subject",
    "category",
    "relative_path",
    "sampling_rate_hz",
    "n_channels",
    "n_samples",
    "channel_names_json",
}


def build_model(checkpoint):
    cfg = checkpoint["model_config"]

    if checkpoint["architecture"] == "cnn":
        return CNNClassifier(
            in_channels=int(cfg["in_channels"]),
            conv_channels=tuple(cfg["conv_channels"]),
            kernel_size=int(cfg["kernel_size"]),
            dropout=float(cfg["dropout"]),
            hidden_dim=int(cfg["hidden_dim"]),
        )

    if checkpoint["architecture"] == "transformer":
        return EEGTransformerClassifier(
            in_channels=int(cfg["in_channels"]),
            patch_size=int(cfg["patch_size"]),
            d_model=int(cfg["d_model"]),
            num_heads=int(cfg["num_heads"]),
            num_encoder_layers=int(cfg["num_encoder_layers"]),
            feedforward_dim=int(cfg["feedforward_dim"]),
            dropout=float(cfg["dropout"]),
            positional_encoding=cfg["positional_encoding"],
            max_tokens=int(
                cfg["tokenization"]["expected_tokens_per_clip"]
            ),
            hidden_dim=int(cfg["hidden_dim"]),
        )

    raise ValueError(
        f"Unsupported architecture: {checkpoint['architecture']}"
    )


def load_test_manifest():
    path = ROOT / "data/interim/dataset_manifest.csv"
    manifest = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    test = manifest[
        (manifest["category"] == "test")
        & (manifest["subject"].isin(SUBJECTS))
    ].copy()

    if len(test) != 11580:
        raise ValueError(
            f"Expected 11580 official test clips, found {len(test)}"
        )

    if test["relative_path"].duplicated().any():
        raise ValueError("Duplicate test paths found.")

    counts = test.groupby("subject").size().to_dict()
    expected = {
        "Dog_3": 4450,
        "Patient_4": 543,
        "Patient_5": 2986,
        "Patient_7": 3601,
    }
    if counts != expected:
        raise ValueError(f"Unexpected subject counts: {counts}")

    return test.reset_index(drop=True)


def load_normalizer(checkpoint, subject, channels):
    saved = checkpoint["normalizer"]

    if saved["fit_subject"] != subject:
        raise ValueError(
            f"Normalizer subject mismatch: {saved['fit_subject']} != {subject}"
        )

    mean = saved["mean"].detach().cpu().numpy()
    scale = saved["scale"].detach().cpu().numpy()

    if mean.shape != (channels,) or scale.shape != (channels,):
        raise ValueError(
            f"Normalizer shape mismatch for {subject}: "
            f"mean={mean.shape}, scale={scale.shape}, channels={channels}"
        )

    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Non-finite normalizer statistics.")

    if np.any(scale <= 0):
        raise ValueError("Normalizer contains non-positive scale values.")

    return mean, scale


def infer_one_experiment(
    folder,
    architecture,
    subject,
    test_rows,
    device,
    batch_size,
):
    checkpoint_path = (
        ROOT / "experiments" / folder / subject / subject
        / architecture / "best_checkpoint.pt"
    )
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")

    if checkpoint["subject"] != subject:
        raise ValueError(f"Checkpoint subject mismatch: {checkpoint_path}")

    model = build_model(checkpoint)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    channels = int(checkpoint["model_config"]["in_channels"])
    mean, scale = load_normalizer(checkpoint, subject, channels)
    threshold = float(checkpoint["threshold"])

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"Invalid saved threshold: {threshold}")

    rows = []

    for start in range(0, len(test_rows), batch_size):
        batch_rows = test_rows.iloc[start:start + batch_size]

        signals = []
        batch_metadata = []

        for row in batch_rows.itertuples(index=False):
            relative_path = Path(str(row.relative_path))
            full_path = (ROOT / relative_path).resolve()

            try:
                full_path.relative_to(ROOT.resolve())
            except ValueError:
                raise ValueError(
                    f"Test path escapes project root: {relative_path}"
                )

            expected_channels = int(row.n_channels)
            expected_samples = int(row.n_samples)
            expected_rate = float(row.sampling_rate_hz)

            if expected_channels != channels:
                raise ValueError(
                    f"Manifest/checkpoint channel mismatch for "
                    f"{relative_path}: {expected_channels} != {channels}"
                )

            record = load_eeg_mat(
                full_path,
                expected_channels=expected_channels,
                expected_samples=expected_samples,
                expected_sampling_rate=expected_rate,
            )

            expected_names = json.loads(row.channel_names_json)
            if record.channel_names != expected_names:
                raise ValueError(
                    f"Channel order mismatch in {relative_path}"
                )

            normalized = (
                (record.data - mean[:, None]) / scale[:, None]
            ).astype(np.float32)

            if not np.isfinite(normalized).all():
                raise ValueError(
                    f"Non-finite normalized signal: {relative_path}"
                )

            signals.append(normalized)
            batch_metadata.append({
                "subject": subject,
                "experiment": folder,
                "architecture": checkpoint["architecture"],
                "clip": relative_path.name,
                "relative_path": str(relative_path),
                "threshold": threshold,
            })

        batch_array = np.stack(signals, axis=0)
        input_tensor = torch.from_numpy(batch_array).to(device)

        with torch.inference_mode():
            logits = model(input_tensor)
            probabilities = torch.sigmoid(logits)

        logits_np = logits.detach().cpu().numpy().reshape(-1)
        probabilities_np = probabilities.detach().cpu().numpy().reshape(-1)

        if len(logits_np) != len(batch_metadata):
            raise RuntimeError("Model output count does not match batch size.")

        if not np.isfinite(logits_np).all():
            raise RuntimeError("Non-finite model logits.")

        if (
            not np.isfinite(probabilities_np).all()
            or np.any(probabilities_np < 0)
            or np.any(probabilities_np > 1)
        ):
            raise RuntimeError("Invalid model probabilities.")

        for metadata, logit, probability in zip(
            batch_metadata, logits_np, probabilities_np
        ):
            metadata["logit"] = float(logit)
            metadata["probability"] = float(probability)
            rows.append(metadata)

        completed = min(start + len(batch_rows), len(test_rows))
        print(
            f"  {folder:11} {subject:10}: "
            f"{completed}/{len(test_rows)} clips",
            flush=True,
        )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    torch.set_num_threads(2)

    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    test = load_test_manifest()
    output_dir = ROOT / "results/test_evaluation/predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_predictions = []

    for folder, architecture in EXPERIMENTS.items():
        for subject in SUBJECTS:
            print(f"\nRunning {folder} | {subject}", flush=True)

            subject_rows = test[test["subject"] == subject].reset_index(
                drop=True
            )

            predictions = infer_one_experiment(
                folder=folder,
                architecture=architecture,
                subject=subject,
                test_rows=subject_rows,
                device=device,
                batch_size=args.batch_size,
            )

            expected_count = len(subject_rows)
            if len(predictions) != expected_count:
                raise RuntimeError(
                    f"Prediction count mismatch for {folder}/{subject}"
                )

            if predictions["clip"].duplicated().any():
                raise RuntimeError(
                    f"Duplicate predictions for {folder}/{subject}"
                )

            output_path = (
                output_dir / f"{folder}_{subject}_predictions.csv"
            )
            predictions.to_csv(output_path, index=False)
            print("  Saved:", output_path.relative_to(ROOT))

            all_predictions.append(predictions)

    combined = pd.concat(all_predictions, ignore_index=True)

    expected_total = 11580 * 3
    if len(combined) != expected_total:
        raise RuntimeError(
            f"Expected {expected_total} predictions, found {len(combined)}"
        )

    if combined.duplicated(
        subset=["experiment", "subject", "clip"]
    ).any():
        raise RuntimeError("Duplicate experiment/subject/clip predictions.")

    combined_path = output_dir / "all_test_predictions.csv"
    combined.to_csv(combined_path, index=False)

    print("\n===== INFERENCE COMPLETE =====")
    print("Total predictions:", len(combined))
    print("Unique test clips:", combined["clip"].nunique())
    print("Experiments:", combined["experiment"].nunique())
    print("Output:", combined_path.relative_to(ROOT))
    print("Ground-truth answer key was not read.")


if __name__ == "__main__":
    main()
