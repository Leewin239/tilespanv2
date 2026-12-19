"""Measure collective regions on real Qwen activations without in-step sync."""

import os
import torch
import torch.distributed as dist

samples = {"ag": [], "rs": [], "ar": []}


def begin(buffers, operation):
    traced = os.environ.get("TILESPAN_NVTX", "0") == "1"
    if traced:
        torch.cuda.nvtx.range_push(f"tilespan/{operation}/layer{buffers.layer_number}")
    target = int(os.environ.get("TILESPAN_REGION_TIMING", "0"))
    if not target or getattr(buffers, "layer_number", None) != target:
        return (operation, None, None, True) if traced else None
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    return operation, start, end, traced


def finish(ticket):
    if ticket is not None:
        operation, start, end, traced = ticket
        if end is not None:
            end.record()
            samples[operation].append((start, end))
        if traced:
            torch.cuda.nvtx.range_pop()


def report():
    if not int(os.environ.get("TILESPAN_REGION_TIMING", "0")):
        return
    steps = int(os.environ.get("MEGATRON_TRAIN_ITERS", "201"))
    torch.cuda.synchronize()
    for operation, events in samples.items():
        counts = torch.tensor(len(events), dtype=torch.int64, device="cuda")
        dist.all_reduce(counts, op=dist.ReduceOp.MIN)
        if counts.item() < steps:
            raise RuntimeError(f"incomplete real-model {operation} timing: {counts.item()} < {steps}")
        # First-use reference checks invoke replacement forwards before the
        # actual training forward. The final N calls are the N training steps.
        selected = events[-steps:]
        times = torch.tensor([a.elapsed_time(b) for a, b in selected], device="cuda")
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        if dist.get_rank() == 0:
            print(f"TILESPAN_REGION_SAMPLES op={operation} total={len(events)} training={steps}", flush=True)
            for step, value in enumerate(times.tolist()):
                print(f"TILESPAN_REGION_TIME op={operation} sample={step} milliseconds={value:.6f}", flush=True)
