#!/usr/bin/env python
"""Verify that the installed PyTorch build can execute CUDA operations.

Run:
    python scripts/verify_gpu.py

The script performs an actual matrix multiplication rather than relying only on
``torch.cuda.is_available()``.
"""

from __future__ import annotations

import sys


def main() -> int:
    try:
        import torch
    except ImportError:
        print("torch is not installed in this environment.")
        return 1

    print(f"PyTorch version : {torch.__version__}")
    print(f"Built CUDA      : {torch.version.cuda}")
    print(f"CUDA available  : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("\nNo CUDA device is visible to PyTorch.")
        return 1

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU             : {name}")
    print(f"Compute cap.    : {cap}")

    try:
        x = torch.tensor([2.0], device="cuda")
        y = (x * x).item()
        if y != 4.0:
            raise RuntimeError(f"Unexpected CUDA result: {y}")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        a = torch.randn(256, 256, device="cuda", dtype=dtype)
        b = torch.randn(256, 256, device="cuda", dtype=dtype)
        _ = (a @ b).float().sum().item()
    except Exception as exc:  # noqa: BLE001
        print(f"\nGPU computation FAILED: {exc}")
        print("Install a PyTorch build compatible with the CUDA driver and GPU architecture.")
        return 1

    free, total = torch.cuda.mem_get_info()
    print(f"VRAM            : {free / 1e9:.1f} GB free / {total / 1e9:.1f} GB total")
    print(f"\nGPU computation succeeded ({dtype}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
