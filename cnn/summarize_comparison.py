#!/usr/bin/env python3
"""Print the fixed-split GNN/CNN accuracy and phase-aware resource tables."""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any

import torch


SEEDS = (8026728, 8026729, 8026730)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def mean(values: list[float]) -> float:
    return statistics.mean(values)


def r2_metrics(record: dict[str, Any], target_std: float) -> tuple[float, float]:
    normalized_rmse = math.sqrt(max(0.0, 1.0 - record["r2_standard"]))
    return normalized_rmse, normalized_rmse * target_std


def fmt(value: float) -> str:
    return f"{value:.4f}"


def main() -> None:
    root = Path(__file__).resolve().parent
    artifacts = root / "artifacts"
    cache_dir = root / "cache"
    gnn = read_json(artifacts / "baseline_resources_test.json")
    cnn_runs = {
        seed: read_json(artifacts / f"cnn_full_seed_{seed}.json")
        for seed in SEEDS
    }

    gnn_records = {record["design"]: record for record in gnn["records"]}
    designs = list(gnn_records)
    cnn_records: dict[int, dict[str, dict[str, Any]]] = {}
    for seed, run in cnn_runs.items():
        records = {record["design"]: record for record in run["test_records"]}
        if len(records) != len(run["test_records"]) or set(records) != set(designs):
            raise ValueError(f"seed {seed} test designs differ from the GNN baseline")
        cnn_records[seed] = records

    target_stds: dict[str, float] = {}
    for design in designs:
        cache = torch.load(cache_dir / f"{design}.endpoint-cone-v0.pt", map_location="cpu")
        targets = cache["target_arrival"].reshape(-1).double()
        target_stds[design] = float(targets.std(unbiased=False))

    print("### Held-out per-design accuracy")
    print()
    print("| Design | Model / seed | Compatibility R2 | Standard R2 | nRMSE | RMSE (source target units) | Target SD |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")

    for design in designs:
        target_std = target_stds[design]
        models = [("GNN", gnn_records[design])]
        models.extend((str(seed), cnn_records[seed][design]) for seed in SEEDS)
        for label, record in models:
            normalized_rmse, rmse = r2_metrics(record, target_std)
            print(
                f"| {design} | {label} | {fmt(record['r2_compatibility'])} "
                f"| {fmt(record['r2_standard'])} | {fmt(normalized_rmse)} "
                f"| {rmse:.3f} | {target_std:.3f} |"
            )

    print()
    print("### Per-design CNN seed variability (mean +/- sample SD, n=3)")
    print()
    print("| Design | Compatibility R2 | Standard R2 | nRMSE | RMSE (source target units) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for design in designs:
        seed_records = [cnn_records[seed][design] for seed in SEEDS]
        nrmse_values = [
            r2_metrics(record, target_stds[design])[0]
            for record in seed_records
        ]
        rmse_values = [
            r2_metrics(record, target_stds[design])[1]
            for record in seed_records
        ]
        measures = {
            "compatibility": [record["r2_compatibility"] for record in seed_records],
            "standard": [record["r2_standard"] for record in seed_records],
            "nrmse": nrmse_values,
            "rmse": rmse_values,
        }
        rendered = [
            f"{mean(values):.4f} +/- {statistics.stdev(values):.4f}"
            for values in measures.values()
        ]
        print(f"| {design} | " + " | ".join(rendered) + " |")

    print()
    print("### Seven-design macro means")
    print()
    print("| Model / seed | Compatibility R2 | Standard R2 | Mean per-design nRMSE | Mean per-design RMSE (source target units) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    macro: dict[str, dict[str, float]] = {}
    for label, records in [("GNN", gnn_records)] + [
        (str(seed), cnn_records[seed]) for seed in SEEDS
    ]:
        ordered = [records[design] for design in designs]
        nrmse_values = [
            r2_metrics(records[design], target_stds[design])[0]
            for design in designs
        ]
        rmse_values = [
            r2_metrics(records[design], target_stds[design])[1]
            for design in designs
        ]
        macro[label] = {
            "compatibility": mean([record["r2_compatibility"] for record in ordered]),
            "standard": mean([record["r2_standard"] for record in ordered]),
            "nrmse": mean(nrmse_values),
            "rmse": mean(rmse_values),
        }
        values = macro[label]
        print(
            f"| {label} | {fmt(values['compatibility'])} | {fmt(values['standard'])} "
            f"| {fmt(values['nrmse'])} | {values['rmse']:.3f} |"
        )

    print()
    print("### Seed variability of the seven-design macro means (sample SD, n=3)")
    print()
    print("| CNN macro metric | Mean across seeds | Sample SD |")
    print("| --- | ---: | ---: |")
    for metric in ("compatibility", "standard", "nrmse", "rmse"):
        values = [macro[str(seed)][metric] for seed in SEEDS]
        print(f"| {metric} | {mean(values):.4f} | {statistics.stdev(values):.4f} |")

    cards = [read_json(path) for path in cache_dir.glob("*.data-card.json")]
    test_cards = [card for card in cards if card["split"] == "test"]
    total_cache_mib = sum(card["cache_bytes"] for card in cards) / 1024**2
    test_cache_mib = sum(card["cache_bytes"] for card in test_cards) / 1024**2
    total_extract = sum(card["extraction_seconds"] for card in cards)
    test_extract = sum(card["extraction_seconds"] for card in test_cards)
    gnn_test = gnn["test_mean"]
    cnn_inference_totals = [cnn_runs[seed]["test_total_inference_seconds"] for seed in SEEDS]

    print()
    print("### CPU resource phases")
    print()
    print("| Phase | GNN baseline | CNN |")
    print("| --- | --- | --- |")
    print(
        f"| Parameters / model storage | {gnn['parameter_count']:,}; checkpoint "
        f"{gnn['checkpoint_bytes']:,} bytes ({gnn['checkpoint_mib']:.3f} MiB) "
        f"| {cnn_runs[SEEDS[0]]['parameter_count']:,}; FP32 weights "
        f"{cnn_runs[SEEDS[0]]['parameter_count'] * 4:,} bytes "
        f"({cnn_runs[SEEDS[0]]['fp32_parameter_mib']:.3f} MiB); no serialized CNN checkpoint recorded |"
    )
    print(
        f"| Input storage / preprocessing | Graphs loaded per design; mean held-out "
        f"load {gnn_test['load_seconds']:.3f} s + preparation "
        f"{gnn_test['preparation_seconds']:.3f} s/design "
        f"| Endpoint caches: {test_cache_mib:.3f} MiB held-out, "
        f"{total_cache_mib:.3f} MiB all 21; extraction {test_extract:.3f} s held-out, "
        f"{total_extract:.3f} s all 21 |"
    )
    print(
        f"| CPU inference | {gnn_test['inference_seconds']:.3f} s/design mean "
        f"(sequential graph inference) "
        f"| Batched cached-tensor forward pass: {mean(cnn_inference_totals):.3f} s "
        f"mean total across seven designs over 3 seeds "
        f"({mean(cnn_inference_totals) / len(designs):.3f} s/design) |"
    )
    cnn_rss = [cnn_runs[seed]["peak_rss_mib"] for seed in SEEDS]
    print(
        f"| Process peak RSS (non-equivalent) | {gnn['peak_rss_mib']:.3f} MiB "
        f"(sequential held-out profiling process) "
        f"| {min(cnn_rss):.3f} to {max(cnn_rss):.3f} MiB "
        f"(all caches/training/inference process) |"
    )
    print()
    print(
        "Accuracy-derived RMSE uses each recorded six-decimal standard R2 and "
        "the population SD of that design's flattened four-channel cached target. "
        "The original target unit scale is not documented in this repository; "
        "RMSE is therefore expressed in the source n_ats numeric units. "
        "Cache/RSS phase boundaries are not equivalent between models."
    )


if __name__ == "__main__":
    main()
