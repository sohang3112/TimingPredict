# Interpretation of the fixed-split CNN experiment

## Bottom line

The three full fixed-split runs are now complete. This is a useful **arrival-time
CNN prototype**, but the measurements do not support presenting it as an
acceptable-accuracy GNN replacement. The 4,836-parameter network is compact and
its cached-tensor forward pass is fast; its held-out accuracy is materially
below the GNN on average, with a large `synth_ram` regression and seed-sensitive
performance on `spm`.

The CNN uses the same fixed 14-train/7-test design split and predicts the same
four arrival-time channels as the GNN. All three result manifests list the
same designs and 34,067 train / 21,977 test endpoint samples. Their `method`
fields were produced by an old static string and incorrectly say “smoke run”;
the manifests and recorded section 6 commands establish that they are full
fixed-split runs. New output from `train_cnn.py` now reports the supplied
training and test cache counts in that field.

## Held-out accuracy

Compatibility R2 preserves the released GNN's reversed `r2_score` argument
order. Standard R2 uses the usual truth-first order. They are separate metrics
and must not be mixed.

The per-design normalized RMSE is
`sqrt(1 - R2_standard) = RMSE / std(truth)`. The target SD below is the
population standard deviation of that design's flattened four-channel
`target_arrival`. Raw RMSE is derived from the recorded six-decimal standard
R2, so the displayed errors are approximate. The repository does not document
the SI scaling of `n_ats`; RMSE is therefore stated in the source target's
numeric units, not labelled as ps or ns.

| Held-out design | Model / seed | Compatibility R2 | Standard R2 | nRMSE | RMSE (source target units) | Target SD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| jpeg_encoder | GNN | 0.8820 | 0.8632 | 0.3698 | 3.430 | 9.274 |
| jpeg_encoder | 8026728 | 0.8788 | 0.8404 | 0.3996 | 3.705 | 9.274 |
| jpeg_encoder | 8026729 | 0.9233 | 0.9138 | 0.2936 | 2.723 | 9.274 |
| jpeg_encoder | 8026730 | 0.8894 | 0.8583 | 0.3764 | 3.491 | 9.274 |
| usbf_device | GNN | 0.9252 | 0.9360 | 0.2530 | 1.396 | 5.517 |
| usbf_device | 8026728 | 0.9357 | 0.9427 | 0.2393 | 1.320 | 5.517 |
| usbf_device | 8026729 | 0.9290 | 0.9359 | 0.2532 | 1.397 | 5.517 |
| usbf_device | 8026730 | 0.9415 | 0.9446 | 0.2355 | 1.299 | 5.517 |
| aes192 | GNN | 0.8605 | 0.8223 | 0.4216 | 3.140 | 7.447 |
| aes192 | 8026728 | 0.9484 | 0.9374 | 0.2502 | 1.863 | 7.447 |
| aes192 | 8026729 | 0.9685 | 0.9647 | 0.1878 | 1.399 | 7.447 |
| aes192 | 8026730 | 0.9463 | 0.9348 | 0.2552 | 1.901 | 7.447 |
| xtea | GNN | 0.9135 | 0.8861 | 0.3375 | 1.835 | 5.437 |
| xtea | 8026728 | 0.7889 | 0.8448 | 0.3940 | 2.142 | 5.437 |
| xtea | 8026729 | 0.7718 | 0.8424 | 0.3970 | 2.158 | 5.437 |
| xtea | 8026730 | 0.7354 | 0.8252 | 0.4180 | 2.273 | 5.437 |
| spm | GNN | 0.8975 | 0.8505 | 0.3866 | 0.448 | 1.160 |
| spm | 8026728 | 0.5183 | -0.3839 | 1.1764 | 1.365 | 1.160 |
| spm | 8026729 | 0.8534 | 0.7771 | 0.4721 | 0.548 | 1.160 |
| spm | 8026730 | 0.9033 | 0.8506 | 0.3865 | 0.448 | 1.160 |
| y_huff | GNN | 0.9256 | 0.9255 | 0.2729 | 1.156 | 4.236 |
| y_huff | 8026728 | 0.8818 | 0.9144 | 0.2926 | 1.240 | 4.236 |
| y_huff | 8026729 | 0.9094 | 0.9301 | 0.2643 | 1.120 | 4.236 |
| y_huff | 8026730 | 0.7842 | 0.8612 | 0.3725 | 1.578 | 4.236 |
| synth_ram | GNN | 0.8656 | 0.8678 | 0.3636 | 2.910 | 8.004 |
| synth_ram | 8026728 | -4.8075 | 0.1317 | 0.9318 | 7.458 | 8.004 |
| synth_ram | 8026729 | -5.7430 | 0.0984 | 0.9495 | 7.600 | 8.004 |
| synth_ram | 8026730 | -9.6514 | -0.0634 | 1.0312 | 8.254 | 8.004 |

Per-design mean +/- sample standard deviation over the three CNN seeds:

| Design | Compatibility R2 | Standard R2 | nRMSE | RMSE (source target units) |
| --- | ---: | ---: | ---: | ---: |
| jpeg_encoder | 0.8972 +/- 0.0233 | 0.8708 +/- 0.0383 | 0.3565 +/- 0.0557 | 3.3062 +/- 0.5167 |
| usbf_device | 0.9354 +/- 0.0063 | 0.9411 +/- 0.0046 | 0.2426 +/- 0.0093 | 1.3387 +/- 0.0514 |
| aes192 | 0.9544 +/- 0.0122 | 0.9457 +/- 0.0166 | 0.2311 +/- 0.0376 | 1.7209 +/- 0.2799 |
| xtea | 0.7654 +/- 0.0273 | 0.8375 +/- 0.0107 | 0.4030 +/- 0.0131 | 2.1912 +/- 0.0713 |
| spm | 0.7584 +/- 0.2094 | 0.4146 +/- 0.6925 | 0.6783 +/- 0.4335 | 0.7869 +/- 0.5028 |
| y_huff | 0.8585 +/- 0.0658 | 0.9019 +/- 0.0361 | 0.3098 +/- 0.0561 | 1.3125 +/- 0.2377 |
| synth_ram | -6.7340 +/- 2.5695 | 0.0556 +/- 0.1044 | 0.9709 +/- 0.0530 | 7.7705 +/- 0.4244 |

Seven-design unweighted macro means:

| Model / seed | Compatibility R2 | Standard R2 | Mean per-design nRMSE | Mean per-design RMSE (source target units) |
| --- | ---: | ---: | ---: | ---: |
| GNN | 0.8957 | 0.8788 | 0.3436 | 2.045 |
| CNN 8026728 | 0.0206 | 0.6039 | 0.5263 | 2.728 |
| CNN 8026729 | -0.0554 | 0.7804 | 0.4025 | 2.420 |
| CNN 8026730 | -0.6359 | 0.7445 | 0.4393 | 2.749 |
| CNN mean +/- sample SD across seeds | -0.2235 +/- 0.3591 | 0.7096 +/- 0.0933 | 0.4560 +/- 0.0636 | 2.632 +/- 0.184 |

## Accuracy criterion and judgment

For this report, define acceptable accuracy for a lightweight replacement as
both:

1. The seven-design macro standard R2 is at least 0.05 below the GNN baseline
   (at least **0.8288**, from `0.8788 - 0.05`); and
2. No held-out design in any seed has standard R2 more than 0.10 below its GNN
   result, and no held-out standard R2 is negative.

This is an explicit decision threshold for this comparison, not a threshold
claimed to have been preregistered. The CNN fails both parts: its three macro
standard-R2 values are 0.6039, 0.7804, and 0.7445 (mean **0.7096 +/- 0.0933**),
all below 0.8288. On `synth_ram`, the CNN scores 0.1317, 0.0984, and -0.0634
versus the GNN's 0.8678; its nRMSE is near or above 1.0. On `spm` (129 test
endpoints), standard R2 ranges from -0.3839 to 0.8506, demonstrating substantial
seed sensitivity. Present this as a **negative/preliminary result**, not as a
successful replacement. The small `xtea` (423 endpoints) and `spm` test sets
also warrant caution about per-design stability.

## Phase-aware CPU/resource comparison

| Phase | GNN baseline | CNN |
| --- | --- | --- |
| Parameters / model storage | 224,838 parameters; checkpoint 946,727 bytes (0.903 MiB) | 4,836 parameters; FP32 weights 19,344 bytes (0.018 MiB); no serialized CNN checkpoint was recorded |
| Input storage / preprocessing | Mean held-out graph load 0.537 s/design; graph preparation 0.056 s/design | Endpoint caches: 357.325 MiB for 7 held-out designs, 911.229 MiB for all 21; extraction 284.666 s held-out, 660.075 s all 21 |
| CPU inference | 2.688 s/design mean, sequential graph inference | Batched cached-tensor forward pass: 1.561 s mean total over the 7 designs across 3 seeds (0.223 s/design); excludes cache loading, feature normalization, and extraction |
| Process peak RSS (not equivalent) | 1,343.496 MiB, sequential held-out profiling process | 3,123.355 to 3,123.926 MiB, process containing all caches, training, and inference |

The CNN uses about 46 times fewer parameters, but its weights are not its
end-to-end footprint: the complete endpoint-cache set is about 911 MiB. The
inference timers have different boundaries; do not report the CNN's forward
time alone as end-to-end latency. The RSS values are explicitly non-equivalent:
the CNN peak includes loading the training and test caches and model training,
whereas the GNN profile processes the held-out graphs sequentially. These
measurements do not establish lower CNN peak memory.

## Scope and reproducibility

This experiment is **arrival-time prediction only**: the output is four
`n_ats` channels per endpoint. It does not predict slack. The input contract
prohibits required-arrival data, and no separate non-leaky slack target has
been established or validated; do not make a slack-prediction claim.

Recreate the tables from the recorded JSON outputs, baseline profile, and
per-design cache files with:

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline \
  python cnn/summarize_comparison.py
```

The generator is [`summarize_comparison.py`](summarize_comparison.py). The
fixed-split commands and original run outputs are recorded in
[`README.md`](README.md); generated JSON/cache files are ignored by Git.
Optional representation/model work remains in [`TODO_LATER.md`](TODO_LATER.md).
