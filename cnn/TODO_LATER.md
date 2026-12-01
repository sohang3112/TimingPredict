# Later CNN research and engineering TODOs

The following work is deliberately outside the minimum needed to report the
current fixed-split comparison.

- [ ] Investigate why the current model underperforms on `synth_ram` and varies
  so much on small designs; inspect per-channel errors and target
  distributions, then test fixes without tuning on the held-out designs.
- [ ] Measure the effect of the 128-token cap and current truncation rates;
  compare sequence/cone lengths and alternative deterministic sampling or
  pooling strategies.
- [ ] Run controlled width/depth and feature-channel ablations; select a model
  on training/validation data without leaking held-out test results.
- [ ] Explore a better graph-to-sequence representation or lightweight
  alternatives (for example, path/topology summaries), while retaining the
  explicit feature allowlist and design-level split.
- [ ] Define and validate a non-leaky slack target if the project needs slack
  prediction rather than the current four-channel arrival-time task.
- [ ] After a stable CPU result exists, evaluate optional GPU training,
  quantization/pruning, distillation, export/deployment, and energy use.
- [ ] Consider broader seeds or alternate design splits only after reporting
  the fixed split faithfully; any new split should remain design-disjoint and
  be identified as a separate experiment.
