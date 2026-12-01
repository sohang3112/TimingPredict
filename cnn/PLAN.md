# CPU-first CNN alternative: execution plan

## Purpose and minimal claim

Build a **lightweight 1-D CNN** that predicts endpoint arrival time from a
fixed-size, timing-aware representation of each endpoint's fan-in cone. Slack
prediction is outside this experiment's scope unless a separate non-leaky slack
target is defined and validated. This is not a drop-in convolution over the
arbitrary netlist graph: a deterministic graph-to-sequence (or
graph-to-small-tensor) adapter is required first. The comparison must therefore
cover accuracy *and* end-to-end cost: parameter count, MACs, model size, CPU
latency, and peak RSS.

The immediate, showable status is already defensible: the released GNN checkpoint
reproduces the paper's reported R2 values (see `BASELINE_REPRO_NOTES.md`).  The
next minimal demo is one CNN representation, one small CNN, and a same-split
evaluation table—not a full hyperparameter search.

## Guardrails for a fair comparison

- Keep the repository's fixed 14-design / 7-design split (`random.seed(8026728)`)
  and report per-design and train/test-average scores.
- Report the existing compatibility R2 first, because `train_gnn.py` deliberately
  reverses the `r2_score` arguments to reproduce the paper.  Also report standard
  `r2_score(truth, prediction)` with that label; R2 is asymmetric, so do not mix
  the two.
- Do not feed `n_atslew`, `n_net_delays`, cell-delay labels, or any derived target
  into CNN inputs.  Check this with an explicit feature allowlist and a leakage
  test.
- Compare the same targets and test designs.  A CNN that predicts only one easier
  scalar is a useful prototype, but must be labelled as such rather than compared
  directly with the GNN's four arrival-time channels.
- Log CPU model loading, graph/tensor preparation, and inference separately.  The
  paper's GNN runtime excludes/does not clearly include all preprocessing, so this
  distinction matters.

## Current baseline: what is known versus what must be measured

The paper reports a Titan RTX, two 2.20-GHz Xeons, and 256 GB system RAM; its MLPs
have three 64-unit hidden layers.  It reports GNN inference runtimes and speed-ups
against OpenROAD, but **does not report parameter count, MACs/FLOPs, GPU VRAM,
peak CPU RAM, training time, or dataset disk size**.  It says its deep GCNII
baseline runs out of memory beyond 20 layers, but gives no memory quantity.

Useful scale facts from Table 1 are 1,544,533 nodes, 1,109,580 net edges, and
1,026,713 cell edges across all 21 designs.  The largest graph (`aes256`) has
290,955 nodes and 189,262 cell edges.  From the code—not a paper claim—the
cell-edge feature is 512 float values; after the loader casts it to float32 this
feature alone is about 369.7 MiB for `aes256` and 2,005.3 MiB across all designs.
This excludes graph indices, node features/labels, net edges, tensors created by
DGL/PyTorch, activations, gradients, and allocator overhead.  `data_graph.py`
loads every graph and transfers it to the selected device at startup, so the
all-design residency is a material baseline cost.

The checked-in `TimingGCN` has about **228,998 trainable parameters** (about
0.87 MiB of FP32 weights), calculated from the declared linear layers.  Thus the
primary resource argument is graph/data/activation movement and full-graph
message-passing, not weight storage.  Establish MACs and observed RAM with a
profiler before claiming a numerical reduction.

## Work plan, ordered for the fastest credible result

### 0. Lock the evaluation contract — CPU, short

- Record the exact environment, checkpoint, command, commit, split, R2 convention,
  and timing methodology.
- Add a single baseline-profiler command that records parameter count, checkpoint
  size, per-design node/edge counts, CPU wall time, and peak RSS.  If a GPU is
  available, also record peak allocated/reserved VRAM.
- Deliverable: `baseline_resources.json` plus a compact comparison-table template.

### 1. Create a deterministic CNN dataset adapter — CPU, preferred

- For each timing endpoint, extract a bounded fan-in cone or top-K topological
  paths.  Order tokens by topological level then stable node ID; pad/truncate and
  save the mask and provenance.
- Start with permitted pin features and compact, permitted edge summaries.  Avoid
  passing the 512-value cell LUT verbatim in the first CNN: use a documented
  low-dimensional summary or learned projection, and account for its cost.
- Cache tensors by design so repeated CPU experiments do not reload/process full
  DGL graphs.  Unit-test shape, determinism, split isolation, masks, and leakage.
- Deliverable: a versioned cache and a small data-card containing sample count,
  tensor shape, cache size, and extraction time.

### 2. Implement the smallest useful model — CPU feasible

- Use a masked depthwise-separable 1-D CNN: input projection -> 2--3 residual
  convolution blocks -> masked pooling -> small regression head.  Begin with
  arrival-time prediction; add slack only when its non-leaky input definition is
  settled.
- Train first on a two-design smoke subset, then the fixed 14-design training set
  with deterministic seeds and early stopping.  A CPU laptop can feasibly validate
  correctness and run a small, bounded experiment; run it overnight only after the
  smoke result is sound.
- Deliverable: model summary, one reproducible train/eval command, and a table of
  per-design R2, parameters, model bytes, CPU latency, peak RSS, and preprocessing
  time.

### 3. Full experiment and tuning — GPU strongly recommended

- Run full-data training, at least 3 seeds, sequence/cone-length ablation, channel
  width/depth ablation, and accuracy-versus-cost Pareto selection.
- Run the identical profiler on a SageMaker GPU notebook; batch only independent
  endpoint tensors and keep the test split design-disjoint.
- GPU is **not logically required** by the method, but is the practical route for
  repeated full-data training, multi-seed results, and ablations on an ASAP
  schedule.  Keep CPU inference as a required result because laptop deployment is
  the stated goal.

### 4. Report the decision — CPU plus optional GPU measurements

- Make one GNN-versus-CNN table with both R2 conventions, parameter count, MACs per
  endpoint and per design, serialized size, cache size, preprocessing, inference,
  peak RSS, and (if applicable) VRAM.
- State the trade-off precisely: accuracy delta on the seven held-out designs in
  exchange for measured CPU/data-footprint savings.  Do not claim that CNN is
  lighter until this table exists.

## Parallel execution (up to three independent tracks after Step 0)

| Track | Can run in parallel | CPU/GPU | Depends on | Output |
| --- | --- | --- | --- | --- |
| A: baseline measurement | Yes | CPU; GPU optional | Step 0 | Resource baseline and fair timing harness |
| B: tensor adapter/cache | Yes | CPU | Step 0 | Deterministic, leak-free endpoint tensors |
| C: CNN skeleton/tests | Yes | CPU | Input-shape contract from B (can stub before it) | Model and training/eval harness |
| D: full training/ablations | No—starts after B+C integrate | GPU recommended | A, B, C | Pareto results |
| E: final report | Mostly parallel with D once first results arrive | CPU | A and initial C result | One comparison table and conclusion |

The shortest critical path is **0 -> B/C integration -> one CPU smoke run ->
comparison table**.  Tracks A and B should start immediately; C can build against
the agreed tensor contract.  D is intentionally deferred until the smoke run
proves the representation is valid.

## Deferred until the minimal comparison works

- CNN distillation from the GNN, quantization/pruning, ONNX export, and hardware
  energy measurement.
- Multiple CNN variants, attention/transformer baselines, path sampling studies,
  and full slack-specific modelling.
- Dataset-format changes, automatic OpenROAD regeneration, and deployment APIs.
