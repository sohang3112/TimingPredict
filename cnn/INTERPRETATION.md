# Interpretation of the current CNN experiment

## Bottom line

This is a useful **arrival-time CNN prototype**, but the current evidence does
not support presenting it as a lightweight replacement that retains acceptable
GNN performance. It is much smaller by parameter count and its cached-tensor
inference is fast, but held-out accuracy is substantially worse and unstable
on some designs. Its observed process peak RSS is also higher than the
sequential held-out GNN profiler's peak, although those memory measurements do
not cover identical phases.

It is fair to present the work as an exploratory result with those limitations
made explicit. Do not frame it as a successful replacement or as a slack
predictor: the current model predicts four arrival-time channels only.

## What was actually run

- The cache command recorded in [`README.md`](README.md) produced all 21
  design caches; the earlier README status table incorrectly said otherwise.
- The result blocks labelled as seeds 8026728 and 8026730 each list all 14
  training designs and all 7 held-out designs, with 34,067 training endpoints
  and 21,977 test endpoints. These are full fixed-split runs, not two-design
  smoke runs.
- The run outputs' `method` field says "two-design-or-more ... smoke run". That
  is a static, misleading label in `train_cnn.py`; the design lists and
  commands show the actual experiment scope.
- Seed 8026729, needed for the plan's three-seed result, is absent. Thus the
  current data are two independent initialization/shuffle runs, not the planned
  three-seed summary.

## Accuracy versus the GNN

The table below gives the **unweighted mean of the seven per-design scores**.
The comparison uses the CPU sequential GNN profiler results in
[`WORKLOG.md`](WORKLOG.md), rather than mixing in scores from a different
execution path. Compatibility R2 reproduces the released GNN's reversed
`r2_score` argument order; standard R2 uses the usual truth-first order. They
are distinct metrics and must not be mixed.

For standard R2, normalized RMSE is
`sqrt(1 - R2_standard) = RMSE / std(truth)` when computed over the same values.
The `macro nRMSE` below is the unweighted mean of that quantity computed
separately for each design; it is **not** `sqrt(1 - macro R2)`. Lower is better;
1.0 corresponds to the error of predicting that design's mean, and values
above 1.0 are possible when R2 is negative.

| Metric (7-design macro mean) | GNN baseline | CNN seed 8026728 | CNN seed 8026730 |
| --- | ---: | ---: | ---: |
| Compatibility R2 | 0.8957 | 0.0206 | -0.6359 |
| Standard R2 | 0.8788 | 0.6039 | 0.7445 |
| Per-design normalized RMSE (mean) | 0.3436 | 0.5263 | 0.4393 |

Per-design **standard** R2 and the corresponding normalized RMSE make the
failure modes clearer:

| Held-out design | GNN R2 | CNN 8026728 R2 | CNN 8026730 R2 | GNN nRMSE | CNN 8026728 nRMSE | CNN 8026730 nRMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| jpeg_encoder | 0.8632 | 0.8404 | 0.8583 | 0.3698 | 0.3996 | 0.3764 |
| usbf_device | 0.9360 | 0.9427 | 0.9446 | 0.2530 | 0.2393 | 0.2355 |
| aes192 | 0.8223 | 0.9374 | 0.9349 | 0.4216 | 0.2502 | 0.2552 |
| xtea | 0.8861 | 0.8448 | 0.8252 | 0.3375 | 0.3940 | 0.4180 |
| spm | 0.8505 | -0.3839 | 0.8506 | 0.3866 | 1.1764 | 0.3865 |
| y_huff | 0.9255 | 0.9144 | 0.8612 | 0.2729 | 0.2926 | 0.3725 |
| synth_ram | 0.8678 | 0.1317 | -0.0634 | 0.3636 | 0.9318 | 1.0312 |

The CNN is competitive or better on a few designs, but there are large
regressions on `synth_ram` in both runs and a severe seed-sensitive regression
on `spm`. The especially small test designs (`spm`: 129 endpoints;
`xtea`: 423) also make per-design results sensitive to a small number of
predictions. The GNN's mean is not retained; therefore an "acceptable
performance" claim needs either a stated acceptance criterion and better
results, or an explicit conclusion that this first representation fails that
criterion.

These nRMSE values are derived from the six-decimal standard R2 values in the
recorded outputs, so they are approximate. They make error relative to each
design's target spread easier to compare, but are not errors in timing units.
The recorded result blocks do not contain raw RMSE or target standard
deviations; report raw RMSE in the original timing units only after adding it
to the metrics output (or recording the matching target scale).

## Size, runtime, and memory

- The CNN has 4,836 trainable parameters (0.018 MiB of FP32 weights), versus
  approximately 228,998 parameters (0.87 MiB) for the checked-in GNN: about
  47 times fewer parameters. This is a genuine model-weight advantage, but
  weights are not the GNN's only or primary memory cost.
- CNN reported test inference totals are 2.282 s and 1.136 s across the seven
  designs. GNN profiler mean inference is 2.688 s/design, or about 18.814 s
  summed over the seven. This suggests a promising inference-only result, not a
  fair end-to-end speedup claim: the CNN uses prebuilt endpoint caches and
  batches tensors, while GNN graph loading and preparation are separately
  measured. CNN graph-to-cache extraction is outside its inference timer.
- CNN process peak RSS is about 3,124 MiB in each run, versus 1,343 MiB for
  the GNN's held-out sequential profiler run. This is not a like-for-like
  memory comparison: the CNN peak includes training and its loaded tensors,
  while the GNN profiler processes one design at a time. Still, the recorded
  evidence does not establish lower observed CPU memory for the CNN.
- Neither MACs nor an end-to-end, phase-matched peak-memory comparison is
  present. The CNN's cache/preprocessing cost and cache footprint must also be
  included before claiming it is lighter in practical use.

## Presentation boundary

The strongest accurate current statement is: *the fixed-size endpoint CNN is a
small-weight, CPU-trainable arrival-time prototype with promising cached
inference latency, but its two-seed held-out accuracy is materially below the
GNN on average and inconsistent on difficult designs; practical memory
reduction has not been demonstrated.* It is suitable for a preliminary
prototype/status update, not as evidence that the original objective has been
achieved.

The immediate steps to make a minimal comparison complete are in
[`TODO_MINIMUM.md`](TODO_MINIMUM.md). Model/representation improvements and
broader research questions are kept separate in [`TODO_LATER.md`](TODO_LATER.md).
