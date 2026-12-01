# CNN experiment runbook

Run these commands from the repository root (`TimingPredict/`). They execute
the implemented portion of [`PLAN.md`](PLAN.md), in order: reproduce the GNN
resource baseline, validate and build the CNN input caches, test the model, and
run the bounded smoke and fixed-split CNN experiments.

## Status: where to resume

The following work has already been run and recorded in
[`WORKLOG.md`](WORKLOG.md):

| README section           | Status   | Completed scope                                                                                      |
| ------------------------ | -------- | ---------------------------------------------------------------------------------------------------- |
| 1. GNN baseline          | Complete | Both the 7-design test and 14-design training profiler runs.                                         |
| 2. Adapter validation    | Complete | Adapter contract tests and deterministic cache checks.                                               |
| 3. Fixed-split caches    | Complete | Deterministic caches built for all 21 designs.                                                       |
| 4. CNN tests             | Complete | All CNN-model tests passed.                                                                          |
| 5. Smoke experiment      | Complete | Two-design training (`cic_decimator`, `usb`) evaluated on `spm`.                                     |
| 6. All-design experiment | Complete | Full 14/7 split runs for three seeds and a phase-aware final comparison.                              |

**Section 6 is complete.** The full cache build and fixed-split CNN runs are
recorded below; do not rebuild caches unless their source data or adapter
changes. See [`INTERPRETATION.md`](INTERPRETATION.md) for the comparison and
its accuracy judgment, and [`TODO_LATER.md`](TODO_LATER.md) for optional
follow-up research.

The commands require:

- the 21 dataset graphs under `data/8_rat/` (for example,
  `data/8_rat/spm.graph.bin`);
- the released GNN checkpoint at `checkpoints/08_atcd_specul/15799.pth` for
  baseline profiling; and
- `uv` plus this project's locked Python environment. First-time setup can use
  `uv sync`; use the commands below without `--offline` if packages have not
  yet been downloaded.

```sh
uv sync
```

For reproducible local runs using an already-populated `uv` cache, every Python
command below uses the same form:

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline python ...
```

Generated files under `cnn/cache/` and `cnn/artifacts/` are intentionally
ignored by Git. Re-running a command replaces the cache or JSON file at its
specified output path.

## 1. Reproduce the sequential CPU GNN baseline

The profiler processes one design at a time and separates graph load,
preparation, and inference. Keep CPU selected so the baseline is comparable to
the CNN's CPU measurements.

```sh
TIMINGPREDICT_DEVICE=cpu UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/profile_gnn_baseline.py \
  --design jpeg_encoder --design usbf_device --design aes192 \
  --design xtea --design spm --design y_huff --design synth_ram \
  --output cnn/artifacts/baseline_resources_test.json
```

```sh
TIMINGPREDICT_DEVICE=cpu UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/profile_gnn_baseline.py \
  --design blabla --design usb_cdc_core --design BM64 --design salsa20 \
  --design aes128 --design wbqspiflash --design cic_decimator --design aes256 \
  --design des --design aes_cipher --design picorv32a --design zipdiv \
  --design genericfir --design usb \
  --output cnn/artifacts/baseline_resources_train.json
```

The split is fixed by seed `8026728`: the first command is the seven held-out
test designs and the second is the fourteen training designs. Do not move a
design between these lists.

## 2. Validate the endpoint-cache adapter

This test reads the small `spm` source graph and checks cache shape,
determinism, padding/provenance, split membership, and the leakage allowlist.

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/test_endpoint_adapter.py
```

Optionally build and determinism-check just that small smoke-test cache:

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/endpoint_adapter.py \
  --design spm --verify-determinism
```

## 3. Build every fixed-split cache

This creates one CPU-only `endpoint-cone-v0` cache and JSON data card per
design. The adapter converts every timing endpoint's variable-sized fan-in cone
into a deterministic, padded `[128, 31]` tensor, with a mask, original node
IDs, four arrival targets, and a data card. `train_cnn.py` deliberately accepts
only these validated cache files: it does not load DGL graphs or re-extract
cones. This makes repeated training fast and ensures preprocessing is measured
separately from training/inference.

Direct training on the raw graphs would require the CNN training script to
repeat this graph traversal, feature summarisation, stable ordering, padding,
leakage checks, and target cleanup for every run. It would also make CPU
inference timing include an uncontrolled amount of graph preparation. Build
the cache once, then reuse the exact same input representation across seeds.

The command is safe to run as one invocation; each design is processed
separately. Uninitialised arrival-time labels in the source graphs are retained
and zero-filled exactly as the released GNN preprocessing does; the corresponding
counts are recorded in each data card.

Output of the command is shown with it:

```sh
$ UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/endpoint_adapter.py \
  --design blabla --design usb_cdc_core --design BM64 --design salsa20 \
  --design aes128 --design wbqspiflash --design cic_decimator --design aes256 \
  --design des --design aes_cipher --design picorv32a --design zipdiv \
  --design genericfir --design usb \
  --design jpeg_encoder --design usbf_device --design aes192 --design xtea \
  --design spm --design y_huff --design synth_ram \
  --verify-determinism
blabla: samples=1614 shape=(1614, 128, 31) extract=20.212s cache=cnn/cache/blabla.endpoint-cone-v0.pt card=cnn/cache/blabla.endpoint-cone-v0.data-card.json
usb_cdc_core: samples=630 shape=(630, 128, 31) extract=5.331s cache=cnn/cache/usb_cdc_core.endpoint-cone-v0.pt card=cnn/cache/usb_cdc_core.endpoint-cone-v0.data-card.json
BM64: samples=1800 shape=(1800, 128, 31) extract=20.749s cache=cnn/cache/BM64.endpoint-cone-v0.pt card=cnn/cache/BM64.endpoint-cone-v0.data-card.json
salsa20: samples=3710 shape=(3710, 128, 31) extract=58.475s cache=cnn/cache/salsa20.endpoint-cone-v0.pt card=cnn/cache/salsa20.endpoint-cone-v0.data-card.json
aes128: samples=5696 shape=(5696, 128, 31) extract=64.896s cache=cnn/cache/aes128.endpoint-cone-v0.pt card=cnn/cache/aes128.endpoint-cone-v0.data-card.json
wbqspiflash: samples=323 shape=(323, 128, 31) extract=4.130s cache=cnn/cache/wbqspiflash.endpoint-cone-v0.pt card=cnn/cache/wbqspiflash.endpoint-cone-v0.data-card.json
cic_decimator: samples=130 shape=(130, 128, 31) extract=1.474s cache=cnn/cache/cic_decimator.endpoint-cone-v0.pt card=cnn/cache/cic_decimator.endpoint-cone-v0.data-card.json
aes256: samples=11200 shape=(11200, 128, 31) extract=111.924s cache=cnn/cache/aes256.endpoint-cone-v0.pt card=cnn/cache/aes256.endpoint-cone-v0.data-card.json
des: samples=2048 shape=(2048, 128, 31) extract=11.788s cache=cnn/cache/des.endpoint-cone-v0.pt card=cnn/cache/des.endpoint-cone-v0.data-card.json
aes_cipher: samples=660 shape=(660, 128, 31) extract=7.545s cache=cnn/cache/aes_cipher.endpoint-cone-v0.pt card=cnn/cache/aes_cipher.endpoint-cone-v0.data-card.json
picorv32a: samples=1920 shape=(1920, 128, 31) extract=26.301s cache=cnn/cache/picorv32a.endpoint-cone-v0.pt card=cnn/cache/picorv32a.endpoint-cone-v0.data-card.json
zipdiv: samples=181 shape=(181, 128, 31) extract=1.857s cache=cnn/cache/zipdiv.endpoint-cone-v0.pt card=cnn/cache/zipdiv.endpoint-cone-v0.data-card.json
genericfir: samples=3811 shape=(3811, 128, 31) extract=37.974s cache=cnn/cache/genericfir.endpoint-cone-v0.pt card=cnn/cache/genericfir.endpoint-cone-v0.data-card.json
usb: samples=344 shape=(344, 128, 31) extract=2.753s cache=cnn/cache/usb.endpoint-cone-v0.pt card=cnn/cache/usb.endpoint-cone-v0.data-card.json
jpeg_encoder: samples=4422 shape=(4422, 128, 31) extract=71.306s cache=cnn/cache/jpeg_encoder.endpoint-cone-v0.pt card=cnn/cache/jpeg_encoder.endpoint-cone-v0.data-card.json
usbf_device: samples=4404 shape=(4404, 128, 31) extract=63.329s cache=cnn/cache/usbf_device.endpoint-cone-v0.pt card=cnn/cache/usbf_device.endpoint-cone-v0.data-card.json
aes192: samples=8096 shape=(8096, 128, 31) extract=81.849s cache=cnn/cache/aes192.endpoint-cone-v0.pt card=cnn/cache/aes192.endpoint-cone-v0.data-card.json
xtea: samples=423 shape=(423, 128, 31) extract=3.289s cache=cnn/cache/xtea.endpoint-cone-v0.pt card=cnn/cache/xtea.endpoint-cone-v0.data-card.json
spm: samples=129 shape=(129, 128, 31) extract=0.483s cache=cnn/cache/spm.endpoint-cone-v0.pt card=cnn/cache/spm.endpoint-cone-v0.data-card.json
y_huff: samples=2391 shape=(2391, 128, 31) extract=36.070s cache=cnn/cache/y_huff.endpoint-cone-v0.pt card=cnn/cache/y_huff.endpoint-cone-v0.data-card.json
synth_ram: samples=2112 shape=(2112, 128, 31) extract=28.340s cache=cnn/cache/synth_ram.endpoint-cone-v0.pt card=cnn/cache/synth_ram.endpoint-cone-v0.data-card.json
```

For a quicker build without the second extraction/hash comparison, remove
`--verify-determinism` only after the adapter test and at least one verified
cache build have passed.

## 4. Test the CNN implementation

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/test_cnn_model.py
```

To inspect the default architecture and parameter count:

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/cnn_model.py
```

## 5. Run the two-design smoke experiment

This verifies the end-to-end training/evaluation path before the all-design
run. Its result is not a GNN comparison: it trains on two designs and tests
only `spm`.

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/train_cnn.py \
  --train-cache cnn/cache/cic_decimator.endpoint-cone-v0.pt \
  --train-cache cnn/cache/usb.endpoint-cone-v0.pt \
  --test-cache cnn/cache/spm.endpoint-cone-v0.pt \
  --epochs 50 \
  --output cnn/artifacts/cnn_smoke_metrics.json
```

## 6. Run the all-design fixed-split experiment

The following is the first directly comparable CNN result: it fits on all 14
training designs and reports both R2 conventions separately for each of the
seven held-out designs. It also records CNN parameter size, training time,
per-design inference time, and process peak RSS in the output JSON.

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/train_cnn.py \
  --train-cache cnn/cache/blabla.endpoint-cone-v0.pt \
  --train-cache cnn/cache/usb_cdc_core.endpoint-cone-v0.pt \
  --train-cache cnn/cache/BM64.endpoint-cone-v0.pt \
  --train-cache cnn/cache/salsa20.endpoint-cone-v0.pt \
  --train-cache cnn/cache/aes128.endpoint-cone-v0.pt \
  --train-cache cnn/cache/wbqspiflash.endpoint-cone-v0.pt \
  --train-cache cnn/cache/cic_decimator.endpoint-cone-v0.pt \
  --train-cache cnn/cache/aes256.endpoint-cone-v0.pt \
  --train-cache cnn/cache/des.endpoint-cone-v0.pt \
  --train-cache cnn/cache/aes_cipher.endpoint-cone-v0.pt \
  --train-cache cnn/cache/picorv32a.endpoint-cone-v0.pt \
  --train-cache cnn/cache/zipdiv.endpoint-cone-v0.pt \
  --train-cache cnn/cache/genericfir.endpoint-cone-v0.pt \
  --train-cache cnn/cache/usb.endpoint-cone-v0.pt \
  --test-cache cnn/cache/jpeg_encoder.endpoint-cone-v0.pt \
  --test-cache cnn/cache/usbf_device.endpoint-cone-v0.pt \
  --test-cache cnn/cache/aes192.endpoint-cone-v0.pt \
  --test-cache cnn/cache/xtea.endpoint-cone-v0.pt \
  --test-cache cnn/cache/spm.endpoint-cone-v0.pt \
  --test-cache cnn/cache/y_huff.endpoint-cone-v0.pt \
  --test-cache cnn/cache/synth_ram.endpoint-cone-v0.pt \
  --epochs 50 --batch-size 128 --learning-rate 0.001 --seed 8026728 \
  --output cnn/artifacts/cnn_full_seed_8026728.json
```

The three recorded runs use the same command and fixed 14/7 design lists;
change only these final options to reproduce the runs:

```text
--seed 8026729 --output cnn/artifacts/cnn_full_seed_8026729.json
--seed 8026730 --output cnn/artifacts/cnn_full_seed_8026730.json
```

Compare each CNN JSON with `baseline_resources_test.json` using the matching
`r2_compatibility` or `r2_standard` field—never mix the two. Cache extraction
time and size are in each design's `*.data-card.json`; the profiler JSON gives
the GNN load/preparation/inference boundaries. Generate the finished accuracy
and resource tables from these artifacts with:

```sh
UV_CACHE_DIR=/tmp/timingpredict-uv-cache uv run --offline \
  python cnn/summarize_comparison.py
```

This finalization does not include sequence-length/channel ablations.

All three recorded run manifests list the same 14 training and 7 held-out
designs, so these are full fixed-split runs despite the historical static
`method` string in the JSON artifacts saying "smoke run". That field is
inaccurate; use the commands and `train_designs`/`test_designs` lists to
identify their scope. The `method` field in future output now reports the
number of supplied training and test design caches.

Outputs for different seeds:

seed 1:

```bash
$ UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
>   uv run --offline python cnn/train_cnn.py \
>   --train-cache cnn/cache/blabla.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/usb_cdc_core.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/BM64.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/salsa20.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/aes128.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/wbqspiflash.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/cic_decimator.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/aes256.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/des.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/aes_cipher.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/picorv32a.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/zipdiv.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/genericfir.endpoint-cone-v0.pt \
>   --train-cache cnn/cache/usb.endpoint-cone-v0.pt \
>   --test-cache cnn/cache/jpeg_encoder.endpoint-cone-v0.pt \
>   --test-cache cnn/cache/usbf_device.endpoint-cone-v0.pt \
>   --test-cache cnn/cache/aes192.endpoint-cone-v0.pt \
>   --test-cache cnn/cache/xtea.endpoint-cone-v0.pt \
>   --test-cache cnn/cache/spm.endpoint-cone-v0.pt \
>   --test-cache cnn/cache/y_huff.endpoint-cone-v0.pt \
>   --test-cache cnn/cache/synth_ram.endpoint-cone-v0.pt \
>   --epochs 50 --batch-size 128 --learning-rate 0.001 --seed 8026728 \
>   --output cnn/artifacts/cnn_full_seed_8026728.json
epoch=1 train_mse=0.163161
epoch=50 train_mse=0.013900
{
  "method": "two-design-or-more endpoint CNN smoke run; not a full fixed-14-design result",
  "seed": 8026728,
  "epochs": 50,
  "batch_size": 128,
  "learning_rate": 0.001,
  "train_designs": [
    "blabla",
    "usb_cdc_core",
    "BM64",
    "salsa20",
    "aes128",
    "wbqspiflash",
    "cic_decimator",
    "aes256",
    "des",
    "aes_cipher",
    "picorv32a",
    "zipdiv",
    "genericfir",
    "usb"
  ],
  "test_designs": [
    "jpeg_encoder",
    "usbf_device",
    "aes192",
    "xtea",
    "spm",
    "y_huff",
    "synth_ram"
  ],
  "train_samples": 34067,
  "test_samples": 21977,
  "feature_normaliser_fit": "training valid tokens only",
  "target_normaliser_fit": "training endpoints only",
  "parameter_count": 4836,
  "fp32_parameter_mib": 0.018,
  "train_seconds": 502.26895,
  "final_train_mse": 0.0139002,
  "test_records": [
    {
      "design": "jpeg_encoder",
      "samples": 4422,
      "inference_seconds": 0.420379,
      "r2_compatibility": 0.878798,
      "r2_standard": 0.840359
    },
    {
      "design": "usbf_device",
      "samples": 4404,
      "inference_seconds": 0.442198,
      "r2_compatibility": 0.935698,
      "r2_standard": 0.942736
    },
    {
      "design": "aes192",
      "samples": 8096,
      "inference_seconds": 0.869764,
      "r2_compatibility": 0.948375,
      "r2_standard": 0.937386
    },
    {
      "design": "xtea",
      "samples": 423,
      "inference_seconds": 0.042868,
      "r2_compatibility": 0.788944,
      "r2_standard": 0.844786
    },
    {
      "design": "spm",
      "samples": 129,
      "inference_seconds": 0.023392,
      "r2_compatibility": 0.518297,
      "r2_standard": -0.383936
    },
    {
      "design": "y_huff",
      "samples": 2391,
      "inference_seconds": 0.276314,
      "r2_compatibility": 0.881816,
      "r2_standard": 0.914357
    },
    {
      "design": "synth_ram",
      "samples": 2112,
      "inference_seconds": 0.207201,
      "r2_compatibility": -4.807456,
      "r2_standard": 0.13168
    }
  ],
  "test_total_inference_seconds": 2.282116,
  "peak_rss_mib": 3123.609
}
```

2nd seed:

```bash
UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/train_cnn.py \
  --train-cache cnn/cache/blabla.endpoint-cone-v0.pt \
  --train-cache cnn/cache/usb_cdc_core.endpoint-cone-v0.pt \
  --train-cache cnn/cache/BM64.endpoint-cone-v0.pt \
  --train-cache cnn/cache/salsa20.endpoint-cone-v0.pt \
  --train-cache cnn/cache/aes128.endpoint-cone-v0.pt \
  --train-cache cnn/cache/wbqspiflash.endpoint-cone-v0.pt \
  --train-cache cnn/cache/cic_decimator.endpoint-cone-v0.pt \
  --train-cache cnn/cache/aes256.endpoint-cone-v0.pt \
  --train-cache cnn/cache/des.endpoint-cone-v0.pt \
  --train-cache cnn/cache/aes_cipher.endpoint-cone-v0.pt \
  --train-cache cnn/cache/picorv32a.endpoint-cone-v0.pt \
  --train-cache cnn/cache/zipdiv.endpoint-cone-v0.pt \
  --train-cache cnn/cache/genericfir.endpoint-cone-v0.pt \
  --train-cache cnn/cache/usb.endpoint-cone-v0.pt \
  --test-cache cnn/cache/jpeg_encoder.endpoint-cone-v0.pt \
  --test-cache cnn/cache/usbf_device.endpoint-cone-v0.pt \
  --test-cache cnn/cache/aes192.endpoint-cone-v0.pt \
  --test-cache cnn/cache/xtea.endpoint-cone-v0.pt \
  --test-cache cnn/cache/spm.endpoint-cone-v0.pt \
  --test-cache cnn/cache/y_huff.endpoint-cone-v0.pt \
  --test-cache cnn/cache/synth_ram.endpoint-cone-v0.pt \
  --epochs 50 --batch-size 128 --learning-rate 0.001 --seed 8026729 \
  --output cnn/artifacts/cnn_full_seed_8026729.json
epoch=1 train_mse=0.168504
epoch=50 train_mse=0.013720
{
  "method": "two-design-or-more endpoint CNN smoke run; not a full fixed-14-design result",
  "seed": 8026729,
  "epochs": 50,
  "batch_size": 128,
  "learning_rate": 0.001,
  "train_designs": [
    "blabla",
    "usb_cdc_core",
    "BM64",
    "salsa20",
    "aes128",
    "wbqspiflash",
    "cic_decimator",
    "aes256",
    "des",
    "aes_cipher",
    "picorv32a",
    "zipdiv",
    "genericfir",
    "usb"
  ],
  "test_designs": [
    "jpeg_encoder",
    "usbf_device",
    "aes192",
    "xtea",
    "spm",
    "y_huff",
    "synth_ram"
  ],
  "train_samples": 34067,
  "test_samples": 21977,
  "feature_normaliser_fit": "training valid tokens only",
  "target_normaliser_fit": "training endpoints only",
  "parameter_count": 4836,
  "fp32_parameter_mib": 0.018,
  "train_seconds": 346.040958,
  "final_train_mse": 0.01372004,
  "test_records": [
    {
      "design": "jpeg_encoder",
      "samples": 4422,
      "inference_seconds": 0.233147,
      "r2_compatibility": 0.923327,
      "r2_standard": 0.913808
    },
    {
      "design": "usbf_device",
      "samples": 4404,
      "inference_seconds": 0.249409,
      "r2_compatibility": 0.929022,
      "r2_standard": 0.9359
    },
    {
      "design": "aes192",
      "samples": 8096,
      "inference_seconds": 0.434481,
      "r2_compatibility": 0.968453,
      "r2_standard": 0.964734
    },
    {
      "design": "xtea",
      "samples": 423,
      "inference_seconds": 0.025526,
      "r2_compatibility": 0.771766,
      "r2_standard": 0.842404
    },
    {
      "design": "spm",
      "samples": 129,
      "inference_seconds": 0.07176,
      "r2_compatibility": 0.853443,
      "r2_standard": 0.777133
    },
    {
      "design": "y_huff",
      "samples": 2391,
      "inference_seconds": 0.136217,
      "r2_compatibility": 0.909403,
      "r2_standard": 0.930147
    },
    {
      "design": "synth_ram",
      "samples": 2112,
      "inference_seconds": 0.114539,
      "r2_compatibility": -5.743049,
      "r2_standard": 0.098412
    }
  ],
  "test_total_inference_seconds": 1.265079,
  "peak_rss_mib": 3123.355
}
```

seed 3:

```bash
$ UV_CACHE_DIR=/tmp/timingpredict-uv-cache \
  uv run --offline python cnn/train_cnn.py \
  --train-cache cnn/cache/blabla.endpoint-cone-v0.pt \
  --train-cache cnn/cache/usb_cdc_core.endpoint-cone-v0.pt \
  --train-cache cnn/cache/BM64.endpoint-cone-v0.pt \
  --train-cache cnn/cache/salsa20.endpoint-cone-v0.pt \
  --train-cache cnn/cache/aes128.endpoint-cone-v0.pt \
  --train-cache cnn/cache/wbqspiflash.endpoint-cone-v0.pt \
  --train-cache cnn/cache/cic_decimator.endpoint-cone-v0.pt \
  --train-cache cnn/cache/aes256.endpoint-cone-v0.pt \
  --train-cache cnn/cache/des.endpoint-cone-v0.pt \
  --train-cache cnn/cache/aes_cipher.endpoint-cone-v0.pt \
  --train-cache cnn/cache/picorv32a.endpoint-cone-v0.pt \
  --train-cache cnn/cache/zipdiv.endpoint-cone-v0.pt \
  --train-cache cnn/cache/genericfir.endpoint-cone-v0.pt \
  --train-cache cnn/cache/usb.endpoint-cone-v0.pt \
  --test-cache cnn/cache/jpeg_encoder.endpoint-cone-v0.pt \
  --test-cache cnn/cache/usbf_device.endpoint-cone-v0.pt \
  --test-cache cnn/cache/aes192.endpoint-cone-v0.pt \
  --test-cache cnn/cache/xtea.endpoint-cone-v0.pt \
  --test-cache cnn/cache/spm.endpoint-cone-v0.pt \
  --test-cache cnn/cache/y_huff.endpoint-cone-v0.pt \
  --test-cache cnn/cache/synth_ram.endpoint-cone-v0.pt \
  --epochs 50 --batch-size 128 --learning-rate 0.001 --seed 8026730 \
  --output cnn/artifacts/cnn_full_seed_8026730.json
epoch=1 train_mse=0.162595
epoch=50 train_mse=0.013705
{
  "method": "two-design-or-more endpoint CNN smoke run; not a full fixed-14-design result",
  "seed": 8026730,
  "epochs": 50,
  "batch_size": 128,
  "learning_rate": 0.001,
  "train_designs": [
    "blabla",
    "usb_cdc_core",
    "BM64",
    "salsa20",
    "aes128",
    "wbqspiflash",
    "cic_decimator",
    "aes256",
    "des",
    "aes_cipher",
    "picorv32a",
    "zipdiv",
    "genericfir",
    "usb"
  ],
  "test_designs": [
    "jpeg_encoder",
    "usbf_device",
    "aes192",
    "xtea",
    "spm",
    "y_huff",
    "synth_ram"
  ],
  "train_samples": 34067,
  "test_samples": 21977,
  "feature_normaliser_fit": "training valid tokens only",
  "target_normaliser_fit": "training endpoints only",
  "parameter_count": 4836,
  "fp32_parameter_mib": 0.018,
  "train_seconds": 498.722996,
  "final_train_mse": 0.01370462,
  "test_records": [
    {
      "design": "jpeg_encoder",
      "samples": 4422,
      "inference_seconds": 0.228863,
      "r2_compatibility": 0.889428,
      "r2_standard": 0.858307
    },
    {
      "design": "usbf_device",
      "samples": 4404,
      "inference_seconds": 0.225026,
      "r2_compatibility": 0.941536,
      "r2_standard": 0.94456
    },
    {
      "design": "aes192",
      "samples": 8096,
      "inference_seconds": 0.416267,
      "r2_compatibility": 0.946331,
      "r2_standard": 0.93485
    },
    {
      "design": "xtea",
      "samples": 423,
      "inference_seconds": 0.030001,
      "r2_compatibility": 0.735447,
      "r2_standard": 0.825247
    },
    {
      "design": "spm",
      "samples": 129,
      "inference_seconds": 0.010411,
      "r2_compatibility": 0.903324,
      "r2_standard": 0.850598
    },
    {
      "design": "y_huff",
      "samples": 2391,
      "inference_seconds": 0.121499,
      "r2_compatibility": 0.78417,
      "r2_standard": 0.861234
    },
    {
      "design": "synth_ram",
      "samples": 2112,
      "inference_seconds": 0.104151,
      "r2_compatibility": -9.651448,
      "r2_standard": -0.063428
    }
  ],
  "test_total_inference_seconds": 1.136218,
  "peak_rss_mib": 3123.926
}
```
