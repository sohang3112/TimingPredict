#!/usr/bin/env python3
"""Train and evaluate the v0 endpoint CNN from prebuilt, design-level caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any

import numpy as np
from sklearn.metrics import r2_score
import torch
from torch.utils.data import DataLoader, TensorDataset

from cnn_model import EndpointCNN, parameter_count
from endpoint_adapter import FEATURE_WIDTH, TARGET_WIDTH, validate_cache


def mib(value: int | float) -> float:
    return round(float(value) / 1024 / 1024, 3)


def peak_rss_mib() -> float:
    # Linux ru_maxrss is KiB; macOS reports bytes.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return mib(value if sys.platform == "darwin" else value * 1024)


def load_cache(path: Path, expected_split: str) -> dict[str, Any]:
    cache = torch.load(path, map_location="cpu")
    validate_cache(cache)
    if cache["metadata"]["split"] != expected_split:
        raise ValueError(f"{path} is {cache['metadata']['split']}, not {expected_split}")
    return cache


def concatenate(caches: list[dict[str, Any]], field: str) -> torch.Tensor:
    return torch.cat([cache[field] for cache in caches], dim=0)


def normalise_features(features: torch.Tensor, mask: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    result = (features - mean) / std
    return result * mask.unsqueeze(-1)


def evaluate(
    model: EndpointCNN,
    caches: list[dict[str, Any]],
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
    batch_size: int,
) -> tuple[list[dict[str, Any]], float]:
    model.eval()
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for cache in caches:
            features = normalise_features(cache["features"], cache["mask"], feature_mean, feature_std)
            predictions: list[torch.Tensor] = []
            started = time.perf_counter()
            for offset in range(0, features.shape[0], batch_size):
                predictions.append(model(features[offset : offset + batch_size], cache["mask"][offset : offset + batch_size]))
            elapsed = time.perf_counter() - started
            prediction = torch.cat(predictions) * target_std + target_mean
            truth = cache["target_arrival"]
            predicted_values = prediction.numpy().reshape(-1)
            truth_values = truth.numpy().reshape(-1)
            records.append(
                {
                    "design": cache["metadata"]["design"],
                    "samples": int(features.shape[0]),
                    "inference_seconds": round(elapsed, 6),
                    # Compatibility mirrors the release's intentionally reversed arguments.
                    "r2_compatibility": round(float(r2_score(predicted_values, truth_values)), 6),
                    "r2_standard": round(float(r2_score(truth_values, predicted_values)), 6),
                }
            )
    return records, sum(record["inference_seconds"] for record in records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", action="append", type=Path, required=True)
    parser.add_argument("--test-cache", action="append", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=8026728)
    parser.add_argument("--output", type=Path, default=Path("cnn/artifacts/cnn_smoke_metrics.json"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    torch.manual_seed(args.seed)
    train_caches = [load_cache(path, "train") for path in args.train_cache]
    test_caches = [load_cache(path, "test") for path in args.test_cache]
    if {cache["metadata"]["design"] for cache in train_caches} & {cache["metadata"]["design"] for cache in test_caches}:
        parser.error("train and test design sets must be disjoint")

    train_features = concatenate(train_caches, "features")
    train_mask = concatenate(train_caches, "mask")
    train_targets = concatenate(train_caches, "target_arrival")
    valid_features = train_features[train_mask]
    feature_mean = valid_features.mean(dim=0)
    feature_std = valid_features.std(dim=0, unbiased=False).clamp_min(1e-6)
    target_mean = train_targets.mean(dim=0)
    target_std = train_targets.std(dim=0, unbiased=False).clamp_min(1e-6)
    normalised_features = normalise_features(train_features, train_mask, feature_mean, feature_std)
    normalised_targets = (train_targets - target_mean) / target_std

    dataset = TensorDataset(normalised_features, train_mask, normalised_targets)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
    model = EndpointCNN(input_features=FEATURE_WIDTH, outputs=TARGET_WIDTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    losses: list[float] = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for features, mask, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(features, mask), targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * features.shape[0]
        losses.append(epoch_loss / len(dataset))
        if epoch == 0 or epoch == args.epochs - 1:
            print(f"epoch={epoch + 1} train_mse={losses[-1]:.6f}", flush=True)
    train_seconds = time.perf_counter() - started
    records, inference_seconds = evaluate(model, test_caches, feature_mean, feature_std, target_mean, target_std, args.batch_size)
    train_cache_noun = "cache" if len(train_caches) == 1 else "caches"
    test_cache_noun = "cache" if len(test_caches) == 1 else "caches"
    result = {
        "method": (
            f"endpoint CNN; {len(train_caches)} supplied training design "
            f"{train_cache_noun}, {len(test_caches)} supplied test design {test_cache_noun}"
        ),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "train_designs": [cache["metadata"]["design"] for cache in train_caches],
        "test_designs": [cache["metadata"]["design"] for cache in test_caches],
        "train_samples": int(train_features.shape[0]),
        "test_samples": int(sum(cache["features"].shape[0] for cache in test_caches)),
        "feature_normaliser_fit": "training valid tokens only",
        "target_normaliser_fit": "training endpoints only",
        "parameter_count": parameter_count(model),
        "fp32_parameter_mib": mib(parameter_count(model) * 4),
        "train_seconds": round(train_seconds, 6),
        "final_train_mse": round(losses[-1], 8),
        "test_records": records,
        "test_total_inference_seconds": round(inference_seconds, 6),
        "peak_rss_mib": peak_rss_mib(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
