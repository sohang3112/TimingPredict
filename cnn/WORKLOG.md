# CNN alternative work log

This is the running record for the CNN alternative only.  Original repository
files are treated as the GNN baseline and are not modified unless explicitly
needed for a fair comparison.

## 2026-12-01 — Step 0 started: evaluation contract and baseline harness

### Scope for this step

- Lock the existing 14/7 design-disjoint split and both R2 conventions.
- Measure the released GNN checkpoint sequentially, separating graph load,
  graph preparation, and inference.  Sequential loading is intentional: the
  original `data_graph.py` retains every graph, while this profiler must expose
  the cost per design without relying on a prospective CNN cache.
- Do not construct a CNN tensor representation or train a CNN in this step.

### Commands already run (parallel read-only discovery)

```sh
pwd && rg --files -g '!*__pycache__*' -g '!*.pyc' | sed -n '1,240p'
sed -n '1,260p' cnn/PLAN.md
sed -n '1,260p' README.md
git status --short
sed -n '1,320p' data_graph.py
sed -n '1,360p' model.py
sed -n '1,360p' train_gnn.py
sed -n '1,320p' BASELINE_REPRO_NOTES.md
sed -n '1,260p' pyproject.toml
find data checkpoints -maxdepth 3 -type f -printf '%p %s bytes\\n'
```

### Discovery output / decisions

- `data/8_rat/` contains all 21 graph files and
  `checkpoints/08_atcd_specul/15799.pth` exists (946,727 bytes).
- The release fixes its split with `random.seed(8026728)` and samples 14 of the
  21 named designs; the CNN must use the same split.
- GNN inputs/labels are established in `data_graph.py`.  In particular,
  `n_atslew`, `n_net_delays`, and `e_cell_delays` are labels/derived labels, so
  they are prohibited from the initial CNN input allowlist.
- `train_gnn.py` reports reversed-argument (compatibility) R2.  The profiler
  records that metric and correctly ordered standard R2 separately.
- Existing `BASELINE_REPRO_NOTES.md` has a successful CPU run of the checkpoint.

### Added harness

`cnn/profile_gnn_baseline.py` loads one graph at a time and mirrors the released
preparation routine.  It writes a machine-readable result to
`cnn/artifacts/baseline_resources.json`; this path is ignored from version
control in the next housekeeping edit if needed.

### Next command (in progress after the harness is syntax-checked)

```sh
TIMINGPREDICT_DEVICE=cpu python3 cnn/profile_gnn_baseline.py \
  --design jpeg_encoder --design usbf_device --design aes192 \
  --design xtea --design spm --design y_huff --design synth_ram \
  --output cnn/artifacts/baseline_resources_test.json
```

This is deliberately the held-out seven-design baseline first: it produces the
first directly comparable CNN test target without delaying the adapter work for
a full 21-design rerun.  A full 21-design resource run remains required before
the final report.

### Environment correction

The system `python3` does not include DGL.  Running through `uv run` selects the
locked project environment (`dgl 1.1.3`, `torch 2.0.1+cpu`).  Directly executing
a script inside `cnn/` initially could not resolve the root-level `device.py`;
the harness now explicitly adds its repository root to `sys.path`.  No GNN
source files were changed.

All subsequent Python commands use this project-venv command form.  The cache is
placed in `/tmp` only to avoid a sandbox write restriction on the user cache;
`uv run` still resolves and runs the repository's existing `.venv`.

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline python ...
```

## 2026-12-01 — Step 0 complete: released GNN resource baseline

### Executed commands

```sh
python3 -m py_compile cnn/profile_gnn_baseline.py

TIMINGPREDICT_DEVICE=cpu UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/profile_gnn_baseline.py \
  --design jpeg_encoder --design usbf_device --design aes192 \
  --design xtea --design spm --design y_huff --design synth_ram \
  --output cnn/artifacts/baseline_resources_test.json

TIMINGPREDICT_DEVICE=cpu UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/profile_gnn_baseline.py \
  --design blabla --design usb_cdc_core --design BM64 --design salsa20 \
  --design aes128 --design wbqspiflash --design cic_decimator --design aes256 \
  --design des --design aes_cipher --design picorv32a --design zipdiv \
  --design genericfir --design usb \
  --output cnn/artifacts/baseline_resources_train.json
```

`python3 -m py_compile` was a standard-library syntax check only; it did not
import the project.  Per the environment policy above, all project Python runs
use `uv run`.

### Results

The complete per-design outputs, feature schemas, timings, checkpoint metadata,
and R2 values are machine-readable in the two JSON files named above.  Generated
artifacts are ignored by `cnn/.gitignore` and can be recreated from these
commands.

| Split | Designs | Mean load s/design | Mean prep s/design | Mean inference s/design | Compatibility R2 | Standard R2 | Process peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 14 | 0.392303 | 0.041270 | 1.775683 | 0.949293 | 0.937349 | 1506.055 |
| Held-out test | 7 | 0.537359 | 0.055637 | 2.687722 | 0.895700 | 0.878777 | 1343.496 |

Held-out per-design compatibility/standard R2: `jpeg_encoder`
0.881973/0.863211, `usbf_device` 0.925176/0.935970, `aes192`
0.860509/0.822262, `xtea` 0.913542/0.886107, `spm` 0.897506/0.850549,
`y_huff` 0.925594/0.925517, and `synth_ram` 0.865599/0.867823.

### Interpretation boundary

These are baseline numbers only.  They are sequential per-design process peaks,
so they cannot be compared directly to the original program's eager all-design
memory residency.  The later final table must label this methodology and use the
same sequential protocol for CNN graph-to-tensor preparation and inference.

### Step 0 deliverables

- Evaluation split, metric definitions, timing boundaries, environment, and
  baseline results are recorded here.
- `cnn/profile_gnn_baseline.py` can reproduce the measurements for any selected
  design set; no GNN code was changed.
- The next step is a data contract and deterministic adapter design.  CNN model
  implementation and training remain intentionally deferred.

## 2026-12-01 — Step 1a complete: input/target contract

### Commands run

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline python -c '...'
rg -n 'n_is_timing_endpt|n_net_delays|e_cell_delays|...'
pdftotext -layout TimingEngine_GraphNN_PreRoutingSlackPrediction.pdf - |
  rg -n -C 18 'Table 2: Pin features|Table 3: Edge features'
```

The first command queried the recorded `jpeg_encoder` baseline schema.  It
reported 238,216 nodes, 176,737 net arcs, 167,960 cell arcs, 4,422 endpoints,
124 topological levels, node `nf` shape `[238216, 10]`, net-edge `ef` shape
`[176737, 2]`, and cell-edge `ef` shape `[167960, 512]`.  Repository search
confirmed the timing-result fields are only used as labels by the release.

The local paper's Tables 2–3 identifies the 10 pin features, 2 net-distance
features, and 512-value LUT layout.  This substantiates the v0 allowlist; it is
not inferred from tensor shapes alone.

### Decision recorded

[`DATA_CONTRACT.md`](DATA_CONTRACT.md) locks a first endpoint-level
arrival-time-only tensor: deterministic 128-node reverse fan-in cone, stable
topological ordering, 31 features/token, explicit cache schema, and a fail-closed
prohibited-field list.  Its 14-value LUT statistic replaces the 512-value raw
LUT, as required for a genuinely lightweight first CNN.

### Next bounded action

Implement the adapter plus its contract tests against one small design first
(`spm`).  No model/training code starts until that cache passes determinism,
mask, endpoint-order, split, and leakage tests.

## 2026-12-01 — Step 1b complete: deterministic endpoint-cache adapter

### Added source and checks

- `endpoint_adapter.py` implements the approved `endpoint-cone-v0` contract
  without importing `data_graph.py`.  It reads only the explicit input
  allowlist while constructing features, then reads `n_ats` only as the
  four-channel target.
- It creates deterministic reverse-BFS cones, stable `(topological level,
  node ID)` ordering, masks/provenance, the documented 14-value LUT summary,
  and a JSON data card alongside each CPU-only PyTorch cache.
- `test_endpoint_adapter.py` verifies the shape/dtypes, padding and endpoint
  invariants, determinism, fixed design split, prohibited-source rejection,
  and data-card writing.
- Every card now reports the retained-cone distribution and an exact
  truncation rate.  This is required context for the fixed `L=128` contract.

### Commands executed

```sh
python3 -m py_compile cnn/endpoint_adapter.py cnn/test_endpoint_adapter.py

UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline \
  python cnn/test_endpoint_adapter.py

UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline \
  python cnn/endpoint_adapter.py --design spm --verify-determinism
```

All four adapter contract tests passed.  The smoke cache is
`cnn/cache/spm.endpoint-cone-v0.pt` (ignored as regenerable) and its data card
records 129 endpoint samples of shape `[129, 128, 31]`, 2,201,590 bytes on
disk, 0.502432 s extraction time, and no truncation (retained cone sizes
10–52, mean 30.007752).

Two small train-design caches were also produced for the bounded training
smoke test below.  `cic_decimator` has 130 samples and 43.846154% truncation;
`usb` has 344 samples and 22.093023% truncation.  These rates are a property
of the initial 128-token representation, not a quality result.

## 2026-12-01 — Step 2 smoke complete: masked depthwise CNN and bounded run

### Added source and checks

- `cnn_model.py` supplies the contracted model: 31-feature input projection,
  two masked depthwise-separable residual 1-D convolution blocks, masked mean
  pooling, and a four-channel arrival-time head.  The default has 4,836
  trainable parameters (19,344 bytes / 0.018 MiB FP32).
- `test_cnn_model.py` proves output shape, parameter count, rejection of an
  empty sequence, and invariance to arbitrary values in padded tokens.
- `train_cnn.py` is a reproducible CPU training/evaluation harness.  It
  validates cache schemas and design split isolation, fits feature statistics
  on *training valid tokens only* and target statistics on *training endpoints
  only*, then reports both R2 conventions per held-out design.

### Commands executed

```sh
python3 -m py_compile cnn/cnn_model.py cnn/test_cnn_model.py cnn/train_cnn.py
UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline python cnn/test_cnn_model.py

UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline \
  python cnn/endpoint_adapter.py --design cic_decimator --design usb --verify-determinism

UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline python cnn/train_cnn.py \
  --train-cache cnn/cache/cic_decimator.endpoint-cone-v0.pt \
  --train-cache cnn/cache/usb.endpoint-cone-v0.pt \
  --test-cache cnn/cache/spm.endpoint-cone-v0.pt --epochs 50 \
  --output cnn/artifacts/cnn_smoke_metrics.json
```

All three CNN-model tests passed.  The bounded run trained 50 epochs on 474
endpoints from the two training designs (final normalised train MSE 0.04597032)
and measured `spm` only: compatibility R2 0.284974, standard R2 0.122443,
0.013697 s inference for 129 endpoints, 4.842762 s training, and 411.137 MiB
process peak RSS.

### Interpretation boundary and next action

This is an end-to-end correctness smoke test, **not** a GNN-versus-CNN
comparison: it uses two of the fourteen training designs and one of the seven
test designs, and the reported process RSS includes Python/PyTorch startup.
The next credible experiment is to build the remaining 19 per-design caches,
fit solely on all fixed 14 training designs, and evaluate all seven held-out
designs under the same sequential timing boundaries as the baseline harness.

## Follow-up status: fixed-split CNN runs recorded

The preceding "next credible experiment" entry records the state at that point
in the log. Subsequent commands and their outputs are captured in
[`README.md`](README.md):

- The deterministic cache command completed for all 21 designs.
- Full 14-train/7-test runs are recorded for seeds 8026728, 8026729, and
  8026730. Their historical static `method` values say smoke run, but their
  manifests establish the full split; future runs now report cache counts.
- The final GNN-vs-CNN comparison and its acceptance judgment are in
  [`INTERPRETATION.md`](INTERPRETATION.md). The optional work remains in
  [`TODO_LATER.md`](TODO_LATER.md).

## 2026-12-01 — Fixed-split comparison finalized

### Commands run

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline \
  python cnn/summarize_comparison.py

UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline \
  python -m py_compile cnn/train_cnn.py cnn/summarize_comparison.py

UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline \
  python cnn/test_cnn_model.py

UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline \
  python cnn/train_cnn.py \
  --train-cache cnn/cache/cic_decimator.endpoint-cone-v0.pt \
  --train-cache cnn/cache/usb.endpoint-cone-v0.pt \
  --test-cache cnn/cache/spm.endpoint-cone-v0.pt \
  --epochs 1 --output /tmp/cnn_scope_label_smoke_140e4bf5.json

git diff --check
```

The summary command reads the three full-run JSON files, the held-out GNN
profile, each held-out endpoint cache, and all 21 cache data cards. It emits
the per-design R2/nRMSE/RMSE table, per-design and macro seed variability, and
separate resource phases. The four-channel target standard deviation is
computed from the cached target tensor; raw RMSE is derived from the recorded
standard R2 and that scale. Since the repository does not declare the timing
unit scale, the report labels RMSE in source `n_ats` numeric units.

Syntax compilation succeeded and all three CNN-model tests passed. The full
three-seed results fail the stated replacement criterion, especially on
`synth_ram`; the interpretation explicitly treats this as a negative/preliminary
result. RSS measurements remain labelled non-equivalent because CNN peaks
include training with all caches while the GNN measurement is sequential
held-out profiling. A one-epoch bounded smoke invocation additionally verified
that future output describes the supplied 2-train/1-test cache scope; it is not
used as an accuracy result.
