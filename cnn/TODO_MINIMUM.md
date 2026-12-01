# Minimum remaining work before presenting a defensible comparison

These are the remaining essentials for closing the current fixed-split
experiment. They do not imply that the CNN already meets the performance goal.

- [x] Run the exact section 6 fixed-split command for the missing third seed,
  `8026729`, and save `cnn/artifacts/cnn_full_seed_8026729.json`.
- [x] Correct the static smoke-run `method` label in `train_cnn.py` so future
  output describes the supplied design scope. For any artifacts to be shared,
  regenerate or clearly annotate the existing two JSON outputs; their listed
  design manifests, not their `method` string, establish that they used the
  full 14/7 split.
- [x] Produce one compact GNN-vs-CNN table for all seven held-out designs.
  Keep compatibility and standard R2 in separate columns, and report
  per-design results plus macro mean and variability across the three seeds.
  Include standard-R2-derived normalized RMSE and raw RMSE in timing units
  (with its target scale if needed). Compare the exact same fixed split and
  four arrival-time channels.
- [x] State an explicit acceptable-accuracy criterion and judge the result
  against it. Include the `synth_ram` regression and seed sensitivity rather
  than hiding them in an average. If this version fails the criterion, present
  it as a negative/preliminary result rather than claiming success.
- [x] Make the resource comparison phase-aware: show model size/parameter
  count, CNN cache size and extraction/preprocessing time, and CPU inference
  time separately. Measure peak RSS under a comparable per-design protocol
  (or clearly label the existing non-equivalent peaks). Do not call inference
  time alone end-to-end latency.
- [x] Close the scope statement: this is arrival-time prediction, not slack
  prediction. Either keep the presentation explicitly limited to arrival
  time, or establish and validate a non-leaky slack target before making a
  slack-prediction claim.

No sequence-length/channel ablation, architecture search, GPU run, or
deployment work is required to present this **minimal** comparison. See
[`TODO_LATER.md`](TODO_LATER.md) for optional follow-up work.
