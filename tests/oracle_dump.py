"""Dump sageattn outputs for one config (vendor-oracle comparison tool).

Runs under whichever venv provides `sageattention` (the ported build or the
reference vendor wheel). Inputs are generated deterministically from --seed,
so two venvs produce bit-identical inputs.

Usage:
  python oracle_dump.py --seed 42 --b 1 --hq 4 --hkv 2 --sq 256 --sk 256 \
      --dtype fp16 --causal 0 --smooth 1 --layout HND --out out.pt
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--b", type=int, default=1)
    ap.add_argument("--hq", type=int, default=4)
    ap.add_argument("--hkv", type=int, default=4)
    ap.add_argument("--sq", type=int, default=256)
    ap.add_argument("--sk", type=int, default=256)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--causal", type=int, default=0)
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--layout", default="HND", choices=["HND", "NHD"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from sageattention import sageattn
    import sageattention

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    D = 128
    torch.manual_seed(args.seed)
    if args.layout == "HND":
        q = torch.randn(args.b, args.hq, args.sq, D, dtype=dtype, device="cuda")
        k = torch.randn(args.b, args.hkv, args.sk, D, dtype=dtype, device="cuda")
        v = torch.randn(args.b, args.hkv, args.sk, D, dtype=dtype, device="cuda")
    else:
        q = torch.randn(args.b, args.sq, args.hq, D, dtype=dtype, device="cuda")
        k = torch.randn(args.b, args.sk, args.hkv, D, dtype=dtype, device="cuda")
        v = torch.randn(args.b, args.sk, args.hkv, D, dtype=dtype, device="cuda")

    out, lse = sageattn(q, k, v, tensor_layout=args.layout,
                        is_causal=bool(args.causal), smooth_k=bool(args.smooth),
                        return_lse=True)
    torch.save({"out": out.cpu(), "lse": lse.cpu(),
                "q": q.cpu(), "k": k.cpu(), "v": v.cpu(),
                "version": sageattention.__version__}, args.out)
    print(f"dumped {args.out} (sageattention {sageattention.__version__})")


if __name__ == "__main__":
    main()