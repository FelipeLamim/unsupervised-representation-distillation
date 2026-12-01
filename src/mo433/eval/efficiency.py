"""Parameter counts, multiply-accumulate counts and batch-1 latency.

MAC convention: one multiply-accumulate in a convolution, a linear layer or
an attention matrix product (QK^T and AV) counts as 1 MAC; FLOPs = 2 x MACs.
Normalization, activations, softmax, pooling and residual additions are not
counted. Counts are per image at the model's actual input size.
"""
from __future__ import annotations

import statistics
import time
from typing import Any, Dict, List

import torch
import torch.nn as nn


def count_params(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def count_macs(model: nn.Module, input_size: int, device: torch.device) -> Dict[str, int]:
    from mo433.models.vit import Attention

    totals = {"conv": 0, "linear": 0, "attention_matmul": 0}
    hooks = []

    def conv_hook(m: nn.Conv2d, inp, out):
        kh, kw = m.kernel_size
        totals["conv"] += int(out.numel() // out.shape[0]) * (m.in_channels // m.groups) * kh * kw

    def linear_hook(m: nn.Linear, inp, out):
        totals["linear"] += int(out.numel() // out.shape[0]) * m.in_features

    def attn_hook(m: Attention, inp, out):
        _, n, c = inp[0].shape
        totals["attention_matmul"] += 2 * n * n * c  # QK^T and AV over all heads

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(linear_hook))
        elif isinstance(mod, Attention):
            hooks.append(mod.register_forward_hook(attn_hook))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, input_size, input_size, device=device))
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    macs = sum(totals.values())
    return {"macs": int(macs), "flops": int(2 * macs), **{"macs_" + k: int(v) for k, v in totals.items()}}


def measure_latency(model: nn.Module, input_size: int, device: torch.device, precision: str, warmup: int, iters: int,
                    channels_last: bool) -> Dict[str, Any]:
    """Batch-1 forward latency of the backbone only (input already on the device, already normalized)."""
    model.eval()
    x = torch.randn(1, 3, input_size, input_size, device=device)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    use_amp = precision == "fp16" and device.type == "cuda"
    times: List[float] = []
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            for _ in range(int(warmup)):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            for _ in range(int(iters)):
                if device.type == "cuda":
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    model(x)
                    end.record()
                    torch.cuda.synchronize(device)
                    times.append(start.elapsed_time(end))
                else:
                    t0 = time.perf_counter()
                    model(x)
                    times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {"precision": precision if (precision == "fp32" or use_amp) else "fp32 (autocast unavailable)",
            "batch_size": 1, "warmup": int(warmup), "iters": int(iters), "input_size": int(input_size),
            "mean_ms": float(statistics.mean(times)), "median_ms": float(statistics.median(times)),
            "p90_ms": float(times[int(0.9 * (len(times) - 1))]), "device": str(device)}
