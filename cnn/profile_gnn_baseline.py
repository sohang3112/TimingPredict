#!/usr/bin/env python3
"""Profile the released TimingGCN checkpoint one design at a time.

This deliberately does not import ``data_graph``: that module eagerly loads all
21 graphs, whereas this harness needs to record per-design loading, preparation,
and inference costs separately.  Graph preparation mirrors data_graph.py so the
model receives the same fields and topological schedule as the released code.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import random
import resource
import sys
import time
from typing import Any

# Allow direct execution from the repository root while keeping all CNN code in
# this subdirectory.  The released modules (device.py and model.py) live one
# level above this file.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import dgl
import numpy as np
from sklearn.metrics import r2_score
import torch

from device import DEVICE, synchronize
from model import TimingGCN


AVAILABLE_DATA = (
    "blabla usb_cdc_core BM64 jpeg_encoder salsa20 usbf_device aes128 "
    "wbqspiflash aes192 cic_decimator xtea aes256 des spm y_huff aes_cipher "
    "picorv32a synth_ram zipdiv genericfir usb"
).split()
SPLIT_SEED = 8026728
random.seed(SPLIT_SEED)
TRAIN_DESIGNS = set(random.sample(AVAILABLE_DATA, 14))


def mib(value: int | float) -> float:
    return round(float(value) / 1024 / 1024, 3)


def current_rss_bytes() -> int | None:
    """Return Linux current resident memory without an optional dependency."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def peak_rss_bytes() -> int:
    # Linux ru_maxrss is KiB; macOS reports bytes.  This project is profiled on
    # Linux in CI/local development, but retain a sensible cross-platform value.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def device_memory() -> dict[str, float] | None:
    if DEVICE.type != "cuda":
        return None
    return {
        "allocated_mib": mib(torch.cuda.max_memory_allocated(DEVICE)),
        "reserved_mib": mib(torch.cuda.max_memory_reserved(DEVICE)),
    }


def prepare_graph(graph: dgl.DGLHeteroGraph) -> tuple[dgl.DGLHeteroGraph, dict[str, Any], float]:
    """Mirror the preprocessing in data_graph.py for one graph."""
    synchronize()
    started = time.perf_counter()
    graph = graph.to(DEVICE)
    graph.ndata["n_net_delays_log"] = torch.log(0.0001 + graph.ndata["n_net_delays"]) + 7.6
    invalid_nodes = torch.abs(graph.ndata["n_ats"]) > 1e20
    graph.ndata["n_ats"][invalid_nodes] = 0
    graph.ndata["n_slews"][invalid_nodes] = 0
    graph.ndata["n_atslew"] = torch.cat(
        [graph.ndata["n_ats"], torch.log(0.0001 + graph.ndata["n_slews"]) + 3], dim=1
    )
    graph.edges["cell_out"].data["ef"] = graph.edges["cell_out"].data["ef"].float()
    graph.edges["cell_out"].data["e_cell_delays"] = graph.edges["cell_out"].data["e_cell_delays"].float()

    net_src, net_dst = graph.edges(etype="net_out", form="uv")
    cell_src, cell_dst = graph.edges(etype="cell_out", form="uv")
    homo = dgl.graph((torch.cat([net_src, cell_src]).cpu(), torch.cat([net_dst, cell_dst]).cpu()))
    topo = [nodes.to(DEVICE) for nodes in dgl.topological_nodes_generator(homo)]
    ts: dict[str, Any] = {
        "input_nodes": (graph.ndata["nf"][:, 1] < 0.5).nonzero().flatten().to(torch.int32),
        "output_nodes": (graph.ndata["nf"][:, 1] > 0.5).nonzero().flatten().to(torch.int32),
        "output_nodes_nonpi": torch.logical_and(
            graph.ndata["nf"][:, 1] > 0.5, graph.ndata["nf"][:, 0] < 0.5
        ).nonzero().flatten().to(torch.int32),
        "pi_nodes": torch.logical_and(
            graph.ndata["nf"][:, 1] > 0.5, graph.ndata["nf"][:, 0] > 0.5
        ).nonzero().flatten().to(torch.int32),
        "po_nodes": torch.logical_and(
            graph.ndata["nf"][:, 1] < 0.5, graph.ndata["nf"][:, 0] > 0.5
        ).nonzero().flatten().to(torch.int32),
        "endpoints": (graph.ndata["n_is_timing_endpt"] > 0.5).nonzero().flatten().to(torch.long),
        "topo": topo,
    }
    synchronize()
    return graph, ts, time.perf_counter() - started


def tensor_schema(fields: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    return {
        name: {"shape": list(value.shape), "dtype": str(value.dtype)}
        for name, value in sorted(fields.items())
    }


def mean_or_none(values: list[float]) -> float | None:
    return round(float(np.mean(values)), 6) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/8_rat"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/08_atcd_specul/15799.pth"))
    parser.add_argument("--output", type=Path, default=Path("cnn/artifacts/baseline_resources.json"))
    parser.add_argument("--design", action="append", choices=AVAILABLE_DATA, help="Repeat to limit profiling.")
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()

    designs = args.design or AVAILABLE_DATA
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")

    run_started = time.perf_counter()
    model = TimingGCN().to(DEVICE).eval()
    checkpoint_started = time.perf_counter()
    model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE))
    checkpoint_seconds = time.perf_counter() - checkpoint_started
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)

    records: list[dict[str, Any]] = []
    for design in designs:
        graph_path = args.data_dir / f"{design}.graph.bin"
        synchronize()
        load_started = time.perf_counter()
        graph = dgl.load_graphs(str(graph_path))[0][0]
        synchronize()
        load_seconds = time.perf_counter() - load_started
        graph, ts, preparation_seconds = prepare_graph(graph)

        record: dict[str, Any] = {
            "design": design,
            "split": "train" if design in TRAIN_DESIGNS else "test",
            "graph_file_bytes": graph_path.stat().st_size,
            "graph_file_mib": mib(graph_path.stat().st_size),
            "nodes": graph.num_nodes(),
            "net_edges": graph.num_edges("net_out"),
            "cell_edges": graph.num_edges("cell_out"),
            "endpoints": int(ts["endpoints"].numel()),
            "topological_levels": len(ts["topo"]),
            "load_seconds": round(load_seconds, 6),
            "preparation_seconds": round(preparation_seconds, 6),
            "node_feature_schema": tensor_schema(graph.ndata),
            "net_edge_feature_schema": tensor_schema(graph.edges["net_out"].data),
            "cell_edge_feature_schema": tensor_schema(graph.edges["cell_out"].data),
        }
        if not args.skip_inference:
            synchronize()
            inference_started = time.perf_counter()
            with torch.no_grad():
                prediction = model(graph, ts, groundtruth=False)[2][:, :4]
            synchronize()
            inference_seconds = time.perf_counter() - inference_started
            truth = graph.ndata["n_atslew"][:, :4]
            prediction_numpy = prediction.cpu().numpy().reshape(-1)
            truth_numpy = truth.cpu().numpy().reshape(-1)
            record.update(
                inference_seconds=round(inference_seconds, 6),
                # Compatibility metric intentionally preserves train_gnn.py's order.
                r2_compatibility=round(float(r2_score(prediction_numpy, truth_numpy)), 6),
                r2_standard=round(float(r2_score(truth_numpy, prediction_numpy)), 6),
            )
        rss = current_rss_bytes()
        if rss is not None:
            record["rss_after_design_mib"] = mib(rss)
        records.append(record)
        print(
            f"{design:15} load={record['load_seconds']:.3f}s "
            f"prepare={record['preparation_seconds']:.3f}s "
            + (f"infer={record['inference_seconds']:.3f}s" if not args.skip_inference else "inference=skipped"),
            flush=True,
        )
        del graph, ts
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    result: dict[str, Any] = {
        "method": "sequential per-design profiling; no endpoint-tensor cache is used",
        "device": str(DEVICE),
        "split_seed": SPLIT_SEED,
        "train_designs": [design for design in AVAILABLE_DATA if design in TRAIN_DESIGNS],
        "test_designs": [design for design in AVAILABLE_DATA if design not in TRAIN_DESIGNS],
        "checkpoint": str(args.checkpoint),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "checkpoint_mib": mib(args.checkpoint.stat().st_size),
        "checkpoint_load_seconds": round(checkpoint_seconds, 6),
        "parameter_count": parameter_count,
        "fp32_parameter_mib": mib(parameter_count * 4),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "dgl": dgl.__version__,
        "records": records,
        "peak_rss_mib": mib(peak_rss_bytes()),
        "cuda_peak_mib": device_memory(),
        "total_wall_seconds": round(time.perf_counter() - run_started, 6),
    }
    for split in ("train", "test"):
        subset = [record for record in records if record["split"] == split]
        result[f"{split}_mean"] = {
            key: mean_or_none([record[key] for record in subset if key in record])
            for key in ("load_seconds", "preparation_seconds", "inference_seconds", "r2_compatibility", "r2_standard")
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
