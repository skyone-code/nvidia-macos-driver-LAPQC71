#!/usr/bin/env python3
"""Measure the cublasLt tiled GEMM on the shapes MSST actually calls.

Only the biased ``addmm`` reaches ``nvk_cublaslt_gemm_tiled``; a plain
``a @ b`` goes through torch's built-in tinyblas and would measure nothing.
So every number here is ``torch.addmm(bias, x, w.t())``.

Usage:
    ./bench_gemm.py                      # 1101x1024x1024, the MSST hot shape
    ./bench_gemm.py --m 1024 --n 1024 --k 1024
    ./bench_gemm.py --check              # also cross-check against fp64 CPU
    ./bench_gemm.py --compared           # chain a couple of MSST-like shapes
"""

import argparse
import statistics
import os
import time

import torch


def bench(m, n, k, iters, warmup, label=""):
    dtype = torch.float32
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    w = torch.randn(n, k, device="cuda", dtype=dtype)
    bias = torch.randn(n, device="cuda", dtype=dtype)
    out = torch.empty(m, n, device="cuda", dtype=dtype)

    # torch.addmm(input, mat1, mat2) with beta != 0 and a bias tensor is the
    # call cuBLASLt gets handed by PyTorch, i.e. exactly nvk_cublaslt_gemm_tiled.
    for _ in range(warmup):
        torch.addmm(bias, x, w.t(), out=out)
    torch.cuda.synchronize()

    # Queue the whole batch and sync once: a per-call cudaDeviceSynchronize on
    # this driver costs far more than a small kernel, and it would masquerade
    # as GEMM time (that is how 256x256 once looked as slow as 512x512).
    batch = int(os.environ.get("BENCH_BATCH", "20"))
    batch = max(1, min(batch, iters))
    samples = []
    for _ in range(iters // batch):
        t0 = time.perf_counter()
        for _ in range(batch):
            torch.addmm(bias, x, w.t(), out=out)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) / batch)

    best = min(samples) * 1e3
    median = statistics.median(samples) * 1e3
    flops = 2.0 * m * n * k
    tag = f" {label}" if label else ""
    print(
        f"{m}x{n}x{k}{tag}: best {best:.3f} ms  median {median:.3f} ms  "
        f"{flops / (median * 1e-3) / 1e12:.2f} TFLOPS (median)  "
        f"{flops / (best * 1e-3) / 1e12:.2f} TFLOPS (best)"
    )
    return median


def check(m, n, k, tolerance=2e-6):
    x = torch.randn(m, k)
    w = torch.randn(n, k)
    bias = torch.randn(n)

    xg = x.cuda()
    wg = w.cuda()
    bg = bias.cuda()
    got = torch.addmm(bg, xg, wg.t()).double().cpu()

    want = torch.addmm(bias.double(), x.double(), w.double().t())
    scale = want.abs().max().item()
    error = (got - want).abs().max().item() / scale
    print(f"numeric check {m}x{n}x{k}: max relative error {error:.3e}")
    assert error <= tolerance, f"relative error {error:.3e} exceeds {tolerance:.1e}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=1101)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--compared", action="store_true")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    name = torch.cuda.get_device_name(0)
    print(f"device: {name}  SMs: {torch.cuda.get_device_properties(0).multi_processor_count}")

    if args.check:
        check(256, 256, 256)
        check(args.m, args.n, args.k, tolerance=1e-5)

    if args.compared:
        for m, n, k in ((1101, 1024, 1024), (1024, 1024, 1024), (876, 1024, 1024)):
            bench(m, n, k, args.iters, args.warmup)
        return

    bench(args.m, args.n, args.k, args.iters, args.warmup)


if __name__ == "__main__":
    main()
