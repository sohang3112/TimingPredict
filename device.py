import os

import torch


_requested_device = os.environ.get("TIMINGPREDICT_DEVICE", "auto").lower()
if _requested_device == "auto":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    DEVICE = torch.device(_requested_device)

if DEVICE.type not in {"cpu", "cuda"}:
    raise ValueError(
        "TIMINGPREDICT_DEVICE must be 'auto', 'cpu', or a CUDA device, "
        f"not {_requested_device!r}"
    )
if DEVICE.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError(
        f"TIMINGPREDICT_DEVICE={_requested_device!r} requested CUDA, "
        "but CUDA is not available"
    )


def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
