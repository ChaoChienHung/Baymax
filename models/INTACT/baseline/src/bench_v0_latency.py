#!/usr/bin/env python3
"""Reproducible V0 (`UnifiedPlatonicJEPA`) parameter count & isolated single-GPU latency benchmark.

Measures:
  1. Exact parameter counts (full module, `platonic_intact` active training graph, and test-time `act_direct` path).
  2. Isolated single-GPU `act_direct` latency (B=1) in both Eager PyTorch and native CUDA Graph replay.

Usage:
  python src/bench_v0_latency.py --ckpt ./runs/platonic_intact.pt --out-file benchmarks/01_libero_40/v0_latency_and_params.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import UnifiedPlatonicJEPA


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def bench_fn(fn, warmup: int = 40, iters: int = 300) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    mean_ms = sum(times_ms) / len(times_ms)
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(times_ms[len(times_ms) // 2], 3),
        "p95_ms": round(times_ms[int(len(times_ms) * 0.95)], 3),
        "hz": round(1000.0 / mean_ms, 1),
    }


def capture_cuda_graph(fn, warmup: int = 10):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            out = fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    torch.cuda.synchronize()
    return graph, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="", help="Optional trained checkpoint path")
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--out-file", type=str, default="benchmarks/01_libero_40/v0_latency_and_params.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = None
    embed_dim = 256
    if args.ckpt and Path(args.ckpt).exists():
        payload = torch.load(args.ckpt, map_location=device, weights_only=False)
        embed_dim = int(payload.get("embed_dim", 256))
    model = UnifiedPlatonicJEPA(
        proprio_dim=12,
        embed_dim=embed_dim,
        chunk_steps=5,
        single_act_dim=7,
        history_size=3,
        siglip_dim=768,
        fiber_rank=16,
        pretrained_backbone=False,
    ).to(device)
    if payload is not None:
        model.load_state_dict(payload["model_state"])
    model.eval()

    breakdown = {
        k: count_params(getattr(model, k))
        for k in [
            "encoder", "projector", "action_encoder", "predictor",
            "pred_proj", "intent_actor", "tangent_head", "frame_head",
        ]
    }
    full_class = count_params(model)
    platonic_train = full_class - breakdown["frame_head"]
    platonic_infer = (
        breakdown["encoder"]
        + breakdown["projector"]
        + breakdown["action_encoder"]
        + breakdown["intent_actor"]
        + breakdown["tangent_head"]
    )

    report: dict = {
        "model": "UnifiedPlatonicJEPA (platonic_intact)",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "params": {
            "full_class_total": full_class,
            "platonic_intact_training_path": platonic_train,
            "platonic_intact_inference_path": platonic_infer,
            "platonic_intact_training_m": round(platonic_train / 1e6, 2),
            "platonic_intact_inference_m": round(platonic_infer / 1e6, 2),
            "breakdown_m": {k: round(v / 1e6, 2) for k, v in breakdown.items()},
        },
        "latency": {},
    }

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        av = torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, device=device)
        wr = torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, device=device)
        pr = torch.randn(1, 12, device=device)
        pa = torch.zeros(1, 35, device=device)
        e = torch.randn(1, 768, device=device)

        report["latency"]["isolated_act_direct_eager"] = bench_fn(
            lambda: model.act_direct(av, wr, pr, pa, mode="platonic_intact", e_siglip=e),
            iters=args.iters,
        )
        with torch.no_grad():
            graph, _ = capture_cuda_graph(
                lambda: model.act_direct(av, wr, pr, pa, mode="platonic_intact", e_siglip=e)
            )
        report["latency"]["isolated_act_direct_cudagraph"] = bench_fn(graph.replay, iters=args.iters)
        report["latency"]["measurement_note"] = (
            "Isolated single-process B=1 act_direct (excluding camera rendering and env.step). "
            "Archived eval_mujoco.py JSONs include multi-process GPU sharing (~34.4 ms in 4-way concurrent 20-shot; 3.89 ms in 10-shot)."
        )

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
