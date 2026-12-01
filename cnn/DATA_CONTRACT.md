# CNN endpoint-tensor data contract (v0)

Status: implemented by `endpoint_adapter.py`; deterministic v0 caches have been
generated for all 21 designs. See [`README.md`](README.md) for the recorded
build command and [`WORKLOG.md`](WORKLOG.md) for implementation checks.

## Objective and unit of prediction

One sample represents one node flagged by `n_is_timing_endpt > 0.5`.  The v0
model predicts that endpoint's four arrival-time channels:

```text
target_arrival = graph.ndata["n_ats"][endpoint_id]  # float32, shape [4]
```

This is an arrival-time-only prototype.  It must not be reported as a
like-for-like slack predictor.  Slack is deferred until its non-leaky feature
and target definition have been reviewed.

Some source graphs mark stray pins with uninitialised `n_ats` values (`+/-inf`
or magnitudes above `1e20`).  The adapter retains these endpoint samples and
replaces only their invalid target elements with zero, matching the released
`data_graph.py` preprocessing.  This is target cleanup, not an input feature or
selection rule; the cache metadata records the affected value and endpoint
counts for every design.

## Split and provenance

- Split exactly once at the *design* level: seed `8026728`, 14 training designs,
  7 held-out designs, matching `data_graph.py` and the GNN baseline.
- The adapter processes one design at a time and writes caches per design.  No
  tensor normalizer is fitted on held-out designs.
- Every sample stores `design`, `endpoint_id`, selected original `node_ids`,
  adapter version, and the source graph filename/size.  This lets a later run
  trace a tensor back to the original netlist graph.

## Explicit input allowlist

The v0 feature builder may read only these source fields:

| Source | Permitted content | Use in v0 |
| --- | --- | --- |
| `ndata["nf"]` | 10 pin features | Copy all 10 values per selected pin.  The paper identifies these as primary-I/O, fanin/fanout, four die-boundary distances, and four EL/RF pin-capacitance values. |
| `edges["net_out"].data["ef"]` | 2 x/y distances | Per-token aggregate over selected incoming net arcs. |
| `edges["cell_out"].data["ef"]` | Cell-library LUT metadata | Per-token fixed, low-dimensional summary only; see below. |
| Graph topology | Directed `net_out` and `cell_out` predecessors and stable node IDs | Select/order the bounded fan-in cone; derive structural counts/depth only. |

The paper defines `cell_out.ef` as 8 validity values, 8 sets of two 7-element
LUT axes, and 8 7×7 LUT value matrices (512 values total).  V0 does **not**
copy those 512 values.  Its deterministic `cell_lut_summary` is:

```text
8 validity values
+ mean and standard deviation of the 112 LUT-axis values
+ mean, standard deviation, minimum, and maximum of the 392 LUT-table values
= 14 values per aggregate
```

The summary for a selected node is the mean over its selected incoming cell
arcs; no such arc yields 14 zeros.  This remains a static library-derived input,
not a timing result, while keeping the first cache small and auditable.

## Prohibited fields (leakage boundary)

The adapter must fail closed if a requested source field is not in the
allowlist.  It must never read these values into features, feature-derived
normalization statistics, selection priority, or token ordering:

| Field | Reason |
| --- | --- |
| `ndata["n_ats"]`, `ndata["n_atslew"]` | Arrival-time/slew target or transformed target. |
| `ndata["n_slews"]` | Target-related timing result. |
| `ndata["n_net_delays"]`, `ndata["n_net_delays_log"]` | Routed net-delay target/derived target. |
| `ndata["n_rats"]` | Required-arrival target data; would leak a slack task. |
| `edges["cell_out"].data["e_cell_delays"]` | Cell-delay supervision target. |
| Checkpoint predictions or any data derived from them | Teacher leakage in the non-distilled v0 model. |

`n_is_timing_endpt` is used only to enumerate targets, never as a token feature.

## Deterministic sequence representation

The adapter will use a bounded reverse fan-in cone, with a provisional maximum
of `L = 128` nodes per endpoint:

1. Start with the endpoint, then perform reverse breadth-first traversal over
   the union of `net_out` and `cell_out`, visiting predecessor IDs in ascending
   order.  Stop after 128 unique nodes.
2. Reorder retained nodes by `(global topological level, node_id)`, which is a
   stable source-to-endpoint sequence.  The endpoint is therefore the final
   valid token.
3. Right-pad to 128 tokens and emit a boolean mask.  Zero padding has no source
   graph provenance and must be ignored by pooling/loss code.

The initial feature width is 31:

```text
10  pin features (`nf`)
 2  mean incoming net x/y distance
14  mean incoming-cell LUT summary
 2  number of selected incoming net/cell arcs
 2  number of selected outgoing net/cell arcs
 1  topological level relative to the endpoint, divided by 128
---
31 features per token
```

Counts and relative level derive only from topology.  The adapter must document
the empirical truncation rate and cone-size distribution before model training;
`L=128` is a small initial contract, not a claim that it captures every path.

## Cache format and required checks

Each design cache will be a PyTorch dictionary with only CPU tensors:

```text
features        float32 [num_endpoints, 128, 31]
mask            bool    [num_endpoints, 128]
target_arrival  float32 [num_endpoints, 4]
endpoint_ids    int64   [num_endpoints]
node_ids        int64   [num_endpoints, 128]  # -1 for padding
metadata        JSON-serializable dictionary
```

Before the cache is accepted, tests must prove: deterministic bytes/tensors for
two runs; every valid token's node ID is unique; mask/padding agreement;
endpoint is the final valid token; source/target shape and dtype; design-level
split isolation; and a source-field allowlist/leakage rejection test.
