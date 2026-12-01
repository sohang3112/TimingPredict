#!/usr/bin/env python3
"""Build deterministic, leak-checked endpoint tensors for the v0 CNN.

The implementation is deliberately independent of :mod:`data_graph`, which
eagerly loads every design and constructs target-derived GNN fields.  Only the
fields listed in ``DATA_CONTRACT.md`` are read while constructing inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path
import random
import time
from typing import Any, Iterable

import dgl
import torch


ADAPTER_VERSION = "endpoint-cone-v0"
SEQUENCE_LENGTH = 128
FEATURE_WIDTH = 31
TARGET_WIDTH = 4
SPLIT_SEED = 8026728
AVAILABLE_DESIGNS = (
    "blabla usb_cdc_core BM64 jpeg_encoder salsa20 usbf_device aes128 "
    "wbqspiflash aes192 cic_decimator xtea aes256 des spm y_huff aes_cipher "
    "picorv32a synth_ram zipdiv genericfir usb"
).split()

# These are source fields, rather than output names.  ``n_ats`` is absent on
# purpose: it is legal as a target but prohibited while building a feature.
INPUT_ALLOWLIST = frozenset(
    {
        "ndata.nf",
        "edges.net_out.ef",
        "edges.cell_out.ef",
        "topology.net_out",
        "topology.cell_out",
    }
)
PROHIBITED_SOURCES = frozenset(
    {
        "ndata.n_ats",
        "ndata.n_atslew",
        "ndata.n_slews",
        "ndata.n_net_delays",
        "ndata.n_net_delays_log",
        "ndata.n_rats",
        "edges.cell_out.e_cell_delays",
        "checkpoint.predictions",
    }
)


def train_designs() -> set[str]:
    """Reproduce the release's split without mutating module-global RNG state."""
    return set(random.Random(SPLIT_SEED).sample(AVAILABLE_DESIGNS, 14))


def split_for_design(design: str) -> str:
    if design not in AVAILABLE_DESIGNS:
        raise ValueError(f"unknown design: {design}")
    return "train" if design in train_designs() else "test"


def require_allowed_sources(requested: Iterable[str]) -> None:
    """Fail closed before any feature extraction can touch an illegal field."""
    requested_set = set(requested)
    prohibited = requested_set & PROHIBITED_SOURCES
    unknown = requested_set - INPUT_ALLOWLIST
    if prohibited or unknown:
        rejected = sorted(prohibited | unknown)
        raise ValueError(f"CNN input source is not allowlisted: {', '.join(rejected)}")


def sanitise_arrival_targets(target_arrival: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Match the release's zero-fill convention for uninitialised labels.

    Dataset graphs use infinite (and potentially otherwise non-finite) arrival
    values for stray pins.  This function is used only after input tensors have
    been constructed; targets never influence feature construction, ordering,
    or normalisation.  Keeping these endpoints with zero-filled labels matches
    ``data_graph.py`` and the GNN profiler's preprocessing.
    """
    if target_arrival.ndim != 2 or target_arrival.shape[1] != TARGET_WIDTH:
        raise ValueError(f"target_arrival must be [samples, {TARGET_WIDTH}]")
    invalid = ~torch.isfinite(target_arrival) | (target_arrival.abs() > 1e20)
    sanitised = torch.where(invalid, torch.zeros_like(target_arrival), target_arrival).to(torch.float32).contiguous()
    return sanitised, int(invalid.sum()), int(invalid.any(dim=1).sum())


def _topological_levels(graph: dgl.DGLHeteroGraph) -> torch.Tensor:
    net_src, net_dst = graph.edges(etype="net_out", form="uv")
    cell_src, cell_dst = graph.edges(etype="cell_out", form="uv")
    homogeneous = dgl.graph((torch.cat([net_src, cell_src]), torch.cat([net_dst, cell_dst])), num_nodes=graph.num_nodes())
    levels = torch.empty(graph.num_nodes(), dtype=torch.int64)
    for level, nodes in enumerate(dgl.topological_nodes_generator(homogeneous)):
        levels[nodes] = level
    return levels


def _adjacency(graph: dgl.DGLHeteroGraph) -> tuple[list[list[int]], list[list[tuple[int, int]]], list[list[tuple[int, int]]]]:
    """Return predecessor IDs and per-node incoming/outgoing typed edge IDs."""
    node_count = graph.num_nodes()
    predecessors: list[set[int]] = [set() for _ in range(node_count)]
    incoming: list[list[tuple[int, int]]] = [[] for _ in range(node_count)]
    outgoing: list[list[tuple[int, int]]] = [[] for _ in range(node_count)]
    for type_index, edge_type in enumerate(("net_out", "cell_out")):
        src, dst = graph.edges(etype=edge_type, form="uv")
        for edge_id, (source, destination) in enumerate(zip(src.tolist(), dst.tolist())):
            predecessors[destination].add(source)
            incoming[destination].append((type_index, edge_id))
            outgoing[source].append((type_index, edge_id))
    return [sorted(nodes) for nodes in predecessors], incoming, outgoing


def _reverse_cone(endpoint_id: int, predecessors: list[list[int]], limit: int) -> tuple[list[int], bool]:
    """Bounded reverse BFS, with ascending predecessor visitation as contracted."""
    selected = {endpoint_id}
    pending: deque[int] = deque([endpoint_id])
    last_processed: int | None = None
    while pending and len(selected) < limit:
        node = pending.popleft()
        last_processed = node
        for predecessor in predecessors[node]:
            if predecessor not in selected:
                selected.add(predecessor)
                pending.append(predecessor)
                if len(selected) == limit:
                    break
    # If the bounded traversal stopped, inspect the unexpanded selected frontier
    # (and the final partially expanded node).  One unseen predecessor proves
    # that the real cone has more than ``limit`` nodes without materialising it.
    truncated = False
    if len(selected) == limit:
        for node in ([last_processed] if last_processed is not None else []) + list(pending):
            if node is not None and any(predecessor not in selected for predecessor in predecessors[node]):
                truncated = True
                break
    return list(selected), truncated


def _lut_summary(cell_features: torch.Tensor, edge_ids: list[int]) -> torch.Tensor:
    """Summarise permitted 512-value cell-library metadata into 14 values."""
    if not edge_ids:
        return torch.zeros(14, dtype=torch.float32)
    features = cell_features[torch.tensor(edge_ids, dtype=torch.int64)].to(torch.float32)
    if features.shape[1] != 512:
        raise ValueError(f"cell_out.ef must have width 512, found {features.shape[1]}")
    validity = features[:, :8].mean(dim=0)
    axes = features[:, 8:120]
    tables = features[:, 120:512]
    statistics = torch.stack(
        (
            axes.mean(),
            axes.std(unbiased=False),
            tables.mean(),
            tables.std(unbiased=False),
            tables.min(),
            tables.max(),
        )
    )
    return torch.cat((validity, statistics))


def _token_features(
    node_id: int,
    selected: set[int],
    level: int,
    endpoint_level: int,
    node_features: torch.Tensor,
    net_features: torch.Tensor,
    cell_features: torch.Tensor,
    incoming: list[list[tuple[int, int]]],
    outgoing: list[list[tuple[int, int]]],
    net_src: torch.Tensor,
    cell_src: torch.Tensor,
    net_dst: torch.Tensor,
    cell_dst: torch.Tensor,
) -> torch.Tensor:
    """Construct the 31 contracted features for one selected pin."""
    typed_sources = (net_src, cell_src)
    typed_destinations = (net_dst, cell_dst)
    selected_incoming = [
        (type_index, edge_id)
        for type_index, edge_id in incoming[node_id]
        if int(typed_sources[type_index][edge_id]) in selected
    ]
    selected_outgoing = [
        (type_index, edge_id)
        for type_index, edge_id in outgoing[node_id]
        if int(typed_destinations[type_index][edge_id]) in selected
    ]
    net_edge_ids = [edge_id for type_index, edge_id in selected_incoming if type_index == 0]
    cell_edge_ids = [edge_id for type_index, edge_id in selected_incoming if type_index == 1]
    net_distance = (
        net_features[torch.tensor(net_edge_ids, dtype=torch.int64)].to(torch.float32).mean(dim=0)
        if net_edge_ids
        else torch.zeros(2, dtype=torch.float32)
    )
    counts = torch.tensor(
        [
            sum(type_index == 0 for type_index, _ in selected_incoming),
            sum(type_index == 1 for type_index, _ in selected_incoming),
            sum(type_index == 0 for type_index, _ in selected_outgoing),
            sum(type_index == 1 for type_index, _ in selected_outgoing),
        ],
        dtype=torch.float32,
    )
    relative_level = torch.tensor([(level - endpoint_level) / SEQUENCE_LENGTH], dtype=torch.float32)
    result = torch.cat(
        (node_features[node_id].to(torch.float32), net_distance, _lut_summary(cell_features, cell_edge_ids), counts, relative_level)
    )
    if result.shape != (FEATURE_WIDTH,):
        raise AssertionError(f"unexpected token width: {tuple(result.shape)}")
    return result


def build_design_cache(design: str, graph_path: Path, sequence_length: int = SEQUENCE_LENGTH) -> dict[str, Any]:
    """Build an in-memory CPU cache for one design under the v0 contract."""
    if sequence_length != SEQUENCE_LENGTH:
        raise ValueError(f"v0 contract fixes sequence_length to {SEQUENCE_LENGTH}")
    require_allowed_sources(INPUT_ALLOWLIST)
    started = time.perf_counter()
    graph = dgl.load_graphs(str(graph_path))[0][0].to("cpu")
    for field, width in (("nf", 10),):
        if field not in graph.ndata or graph.ndata[field].shape[1] != width:
            raise ValueError(f"ndata.{field} must have width {width}")
    for edge_type, field, width in (("net_out", "ef", 2), ("cell_out", "ef", 512)):
        if field not in graph.edges[edge_type].data or graph.edges[edge_type].data[field].shape[1] != width:
            raise ValueError(f"edges.{edge_type}.{field} must have width {width}")
    if "n_is_timing_endpt" not in graph.ndata or "n_ats" not in graph.ndata:
        raise ValueError("graph is missing endpoint flags or arrival-time targets")

    levels = _topological_levels(graph)
    predecessors, incoming, outgoing = _adjacency(graph)
    net_src, net_dst = graph.edges(etype="net_out", form="uv")
    cell_src, cell_dst = graph.edges(etype="cell_out", form="uv")
    endpoint_ids = (graph.ndata["n_is_timing_endpt"] > 0.5).nonzero().flatten().to(torch.int64)
    endpoint_ids, _ = torch.sort(endpoint_ids)
    sample_count = endpoint_ids.numel()
    features = torch.zeros((sample_count, SEQUENCE_LENGTH, FEATURE_WIDTH), dtype=torch.float32)
    mask = torch.zeros((sample_count, SEQUENCE_LENGTH), dtype=torch.bool)
    node_ids = torch.full((sample_count, SEQUENCE_LENGTH), -1, dtype=torch.int64)
    cone_sizes: list[int] = []
    truncated_count = 0

    for sample_index, endpoint_tensor in enumerate(endpoint_ids):
        endpoint_id = int(endpoint_tensor)
        cone, was_truncated = _reverse_cone(endpoint_id, predecessors, SEQUENCE_LENGTH)
        cone_sizes.append(len(cone))
        truncated_count += int(was_truncated)
        cone.sort(key=lambda node_id: (int(levels[node_id]), node_id))
        if cone[-1] != endpoint_id:
            raise ValueError(f"endpoint {endpoint_id} is not last in topological order")
        selected = set(cone)
        endpoint_level = int(levels[endpoint_id])
        for token_index, node_id in enumerate(cone):
            features[sample_index, token_index] = _token_features(
                node_id,
                selected,
                int(levels[node_id]),
                endpoint_level,
                graph.ndata["nf"],
                graph.edges["net_out"].data["ef"],
                graph.edges["cell_out"].data["ef"],
                incoming,
                outgoing,
                net_src,
                cell_src,
                net_dst,
                cell_dst,
            )
        mask[sample_index, : len(cone)] = True
        node_ids[sample_index, : len(cone)] = torch.tensor(cone, dtype=torch.int64)

    target_arrival, sanitised_target_value_count, sanitised_endpoint_count = sanitise_arrival_targets(
        graph.ndata["n_ats"][endpoint_ids, :TARGET_WIDTH]
    )
    cache: dict[str, Any] = {
        "features": features,
        "mask": mask,
        "target_arrival": target_arrival,
        "endpoint_ids": endpoint_ids,
        "node_ids": node_ids,
        "metadata": {
            "adapter_version": ADAPTER_VERSION,
            "design": design,
            "split": split_for_design(design),
            "source_graph": str(graph_path),
            "source_graph_bytes": graph_path.stat().st_size,
            "sequence_length": SEQUENCE_LENGTH,
            "feature_width": FEATURE_WIDTH,
            "target_width": TARGET_WIDTH,
            "sample_count": sample_count,
            "sanitised_target_value_count": sanitised_target_value_count,
            "sanitised_endpoint_count": sanitised_endpoint_count,
            "node_count": graph.num_nodes(),
            "truncated_sample_count": truncated_count,
            "truncation_rate": round(truncated_count / sample_count, 8) if sample_count else 0.0,
            "retained_cone_size": {
                "minimum": min(cone_sizes, default=0),
                "mean": round(sum(cone_sizes) / sample_count, 6) if sample_count else 0.0,
                "p50": int(torch.tensor(cone_sizes, dtype=torch.float32).quantile(0.50).item()) if cone_sizes else 0,
                "p95": int(torch.tensor(cone_sizes, dtype=torch.float32).quantile(0.95).item()) if cone_sizes else 0,
                "maximum": max(cone_sizes, default=0),
            },
            "extraction_seconds": round(time.perf_counter() - started, 6),
        },
    }
    validate_cache(cache)
    return cache


def validate_cache(cache: dict[str, Any]) -> None:
    """Validate all invariants which a v0 cache must satisfy before saving."""
    required = {"features", "mask", "target_arrival", "endpoint_ids", "node_ids", "metadata"}
    if set(cache) != required:
        raise ValueError(f"cache keys must be exactly {sorted(required)}")
    features, mask = cache["features"], cache["mask"]
    target, endpoints, node_ids = cache["target_arrival"], cache["endpoint_ids"], cache["node_ids"]
    if features.dtype != torch.float32 or features.ndim != 3 or features.shape[1:] != (SEQUENCE_LENGTH, FEATURE_WIDTH):
        raise ValueError("features must be float32 [samples, 128, 31]")
    if mask.dtype != torch.bool or mask.shape != features.shape[:2]:
        raise ValueError("mask must be bool [samples, 128]")
    if node_ids.dtype != torch.int64 or node_ids.shape != mask.shape:
        raise ValueError("node_ids must be int64 [samples, 128]")
    if target.dtype != torch.float32 or target.shape != (features.shape[0], TARGET_WIDTH):
        raise ValueError("target_arrival must be float32 [samples, 4]")
    if not torch.isfinite(target).all():
        raise ValueError("target_arrival must contain only finite values")
    if endpoints.dtype != torch.int64 or endpoints.shape != (features.shape[0],):
        raise ValueError("endpoint_ids must be int64 [samples]")
    if not torch.equal(mask, node_ids != -1):
        raise ValueError("mask and node_ids padding disagree")
    if torch.any(features[~mask] != 0):
        raise ValueError("padding features must be zero")
    for sample_index in range(features.shape[0]):
        valid_nodes = node_ids[sample_index][mask[sample_index]]
        if valid_nodes.numel() == 0 or valid_nodes.unique().numel() != valid_nodes.numel():
            raise ValueError("each sample must contain unique valid node IDs")
        if int(valid_nodes[-1]) != int(endpoints[sample_index]):
            raise ValueError("endpoint must be the final valid token")
    metadata = cache["metadata"]
    if metadata.get("split") != split_for_design(metadata.get("design", "")):
        raise ValueError("cache metadata split disagrees with fixed design split")


def deterministic_digest(cache: dict[str, Any]) -> str:
    """Hash semantic cache bytes, excluding elapsed time in metadata."""
    digest = hashlib.sha256()
    for name in ("features", "mask", "target_arrival", "endpoint_ids", "node_ids"):
        value = cache[name].contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.tobytes())
    metadata = dict(cache["metadata"])
    metadata.pop("extraction_seconds", None)
    digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()


def write_cache(cache: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Save the cache and a JSON data card; both contain no graph objects."""
    validate_cache(cache)
    output_dir.mkdir(parents=True, exist_ok=True)
    design = cache["metadata"]["design"]
    cache_path = output_dir / f"{design}.{ADAPTER_VERSION}.pt"
    card_path = output_dir / f"{design}.{ADAPTER_VERSION}.data-card.json"
    torch.save(cache, cache_path)
    metadata = dict(cache["metadata"])
    metadata.update(
        tensor_shapes={
            name: list(cache[name].shape)
            for name in ("features", "mask", "target_arrival", "endpoint_ids", "node_ids")
        },
        cache_bytes=cache_path.stat().st_size,
        deterministic_digest=deterministic_digest(cache),
    )
    card_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return cache_path, card_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", action="append", required=True, choices=AVAILABLE_DESIGNS)
    parser.add_argument("--data-dir", type=Path, default=Path("data/8_rat"))
    parser.add_argument("--output-dir", type=Path, default=Path("cnn/cache"))
    parser.add_argument("--verify-determinism", action="store_true", help="Build each requested cache twice and compare semantic bytes.")
    args = parser.parse_args()
    for design in args.design:
        graph_path = args.data_dir / f"{design}.graph.bin"
        if not graph_path.is_file():
            parser.error(f"missing graph: {graph_path}")
        cache = build_design_cache(design, graph_path)
        if args.verify_determinism:
            duplicate = build_design_cache(design, graph_path)
            if deterministic_digest(cache) != deterministic_digest(duplicate):
                raise RuntimeError(f"non-deterministic cache extraction for {design}")
        cache_path, card_path = write_cache(cache, args.output_dir)
        print(
            f"{design}: samples={cache['metadata']['sample_count']} shape={tuple(cache['features'].shape)} "
            f"extract={cache['metadata']['extraction_seconds']:.3f}s cache={cache_path} card={card_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
