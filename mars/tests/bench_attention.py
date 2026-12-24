"""Performance benchmark: quantized attention vs FP16 attention paths.

Baselines (same device, same shapes, same inputs):
  1. flash_attn_func (FlashAttention-2 Mars build) — the stack's FP16 flash
     attention kernel library (SDK-adjacent same-caliber baseline)
  2. torch SDPA (scaled_dot_product_attention; on this stack the math
     backend is the supported path) — FP16 dense reference
  3. sageattn (this port: INT8-QK quantization + FP16-PV) — the subject

Method: per config, warmup 3 + timed 10 iterations, CUDA-synchronised,
median reported.  FLOPs convention: 4*B*H*S^2*D (non-causal),
2*B*H*S^2*D (causal).  Numerical agreement sageattn vs flash_attn is
reported as an informational row (intrinsic INT8-QK quantization error —
the port is correctness-first, NOT performance-tuned; see AGENTS.md §7).

Output: human-readable table + JSON (--out writes the raw record).
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

D = 128

# (B, Hq, Hkv, Sq, Sk, causal)
GRID = [
    (1, 8, 8, 512, 512, False),
    (1, 8, 8, 512, 512, True),
    (1, 8, 8, 1024, 1024, False),
    (1, 8, 8, 1024, 1024, True),
    (1, 8, 8, 2048, 2048, False),
    (2, 8, 8, 1024, 1024, False),
]

WARMUP = 3
ITERS = 10


def time_fn(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)  # ms
    return statistics.median(ts), min(ts), max(ts)


def flops(b, h, sq, sk, causal):
    return (2 if causal else 4) * b * h * sq * sk * D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="write raw JSON record here")
    ap.add_argument("--no-flash", action="store_true", help="skip flash_attn baseline")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA device required"
    dev = "cuda:0"
    from sageattention import sageattn

    flash = None
    if not args.no_flash:
        try:
            from flash_attn import flash_attn_func
            flash = flash_attn_func
            import flash_attn
            print(f"flash_attn baseline: {flash_attn.__version__}")
        except Exception as e:  # noqa: BLE001
            print(f"flash_attn baseline unavailable ({e}); skipping")

    print(f"sageattn: INT8-QK + FP16-PV (warmup {WARMUP}, iters {ITERS}, median)")
    print(f"{'config':<28} {'impl':<12} {'ms(med)':>9} {'TFLOPS':>8}  note")
    records = []
    for (b, hq, hkv, sq, sk, causal) in GRID:
        torch.manual_seed(1234)
        # HND tensors for sageattn/SDPA; NHD views for flash_attn
        qH = torch.randn(b, hq, sq, D, dtype=torch.float16, device=dev)
        kH = torch.randn(b, hkv, sk, D, dtype=torch.float16, device=dev)
        vH = torch.randn(b, hkv, sk, D, dtype=torch.float16, device=dev)
        cfg = f"B{b} H{hq} Sq{sq} Sk{sk} c{int(causal)}"
        fl = flops(b, hq, sq, sk, causal)

        # 1. sageattn (quantized)
        med, lo, hi = time_fn(lambda: sageattn(qH, kH, vH, is_causal=causal))
        print(f"{cfg:<28} {'sageattn':<12} {med:>9.3f} {fl / med / 1e9:>8.2f}"
              f"  [min {lo:.3f} max {hi:.3f}]")
        rec_sage = dict(config=cfg, impl="sageattn", median_ms=med, min_ms=lo,
                        max_ms=hi, tflops=fl / med / 1e9)

        # 2. flash_attn (FP16 baseline)
        rec_fa = None
        out_fa = None
        if flash is not None:
            qN = qH.transpose(1, 2).contiguous()
            kN = kH.transpose(1, 2).contiguous()
            vN = vH.transpose(1, 2).contiguous()
            med, lo, hi = time_fn(lambda: flash(qN, kN, vN, causal=causal))
            print(f"{'':<28} {'flash_attn':<12} {med:>9.3f} {fl / med / 1e9:>8.2f}"
                  f"  [min {lo:.3f} max {hi:.3f}]")
            rec_fa = dict(config=cfg, impl="flash_attn", median_ms=med, min_ms=lo,
                          max_ms=hi, tflops=fl / med / 1e9)
            out_fa = flash(qN, kN, vN, causal=causal)

        # 3. SDPA (FP16 dense reference; math backend on this stack)
        med, lo, hi = time_fn(lambda: torch.nn.functional.scaled_dot_product_attention(
            qH, kH, vH, is_causal=causal))
        print(f"{'':<28} {'sdpa':<12} {med:>9.3f} {fl / med / 1e9:>8.2f}"
              f"  [min {lo:.3f} max {hi:.3f}]")
        rec_sdpa = dict(config=cfg, impl="sdpa", median_ms=med, min_ms=lo,
                        max_ms=hi, tflops=fl / med / 1e9)

        # informational: quantization error sageattn vs flash_attn (HND compare)
        if out_fa is not None:
            out_sage = sageattn(qH, kH, vH, is_causal=causal)
            err = (out_sage.float() - out_fa.transpose(1, 2).float()).abs().max().item()
            print(f"{'':<28} {'[info]':<12} sageattn-vs-flash_attn maxerr="
                  f"{err:.4f} (intrinsic INT8-QK quantization error)")
            if rec_sage is not None:
                rec_sage["info_vs_flash_maxerr"] = err

        records.append(dict(config=cfg, b=b, hq=hq, hkv=hkv, sq=sq, sk=sk,
                            causal=causal, flops=fl,
                            sageattn=rec_sage, flash_attn=rec_fa, sdpa=rec_sdpa))

    # NOTE: the raw device name carries a product model identifier, which is
    # not allowed in repo-tracked artifacts — record the generic label plus
    # the technical capability tuple instead.
    meta = dict(device="Mars GPU",
                capability=list(torch.cuda.get_device_capability(0)),
                torch=torch.__version__, warmup=WARMUP, iters=ITERS,
                flops_convention="4*B*H*Sq*Sk*D non-causal / 2*... causal")
    try:
        import sageattention
        meta["sageattention"] = sageattention.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import flash_attn
        meta["flash_attn"] = flash_attn.__version__
    except Exception:  # noqa: BLE001
        meta["flash_attn"] = None
    meta["triton"] = None
    try:
        import triton
        meta["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        pass

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(dict(meta=meta, records=records), f, indent=2)
        print(f"\nraw record written: {args.out}")


if __name__ == "__main__":
    main()
