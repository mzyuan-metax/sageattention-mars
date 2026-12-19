"""Compare two oracle_dump.py outputs (ported build vs reference vendor wheel).

Usage: python oracle_compare.py vendor.pt mine.pt [--gate 5e-3]
"""
import argparse
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vendor_pt")
    ap.add_argument("mine_pt")
    ap.add_argument("--gate", type=float, default=5e-3)
    args = ap.parse_args()

    a = torch.load(args.vendor_pt)
    b = torch.load(args.mine_pt)
    # inputs must be bit-identical (same seed/torch)
    for t in ("q", "k", "v"):
        assert torch.equal(a[t], b[t]), f"input mismatch on {t} — seeds/torch differ!"
    out_err = (a["out"].float() - b["out"].float()).abs().max().item()
    lse_err = (a["lse"].float() - b["lse"].float()).abs().max().item()
    dtype_match = a["out"].dtype == b["out"].dtype
    ok = out_err <= args.gate and lse_err <= args.gate and dtype_match
    print(f"out maxerr={out_err:.6f} lse maxerr={lse_err:.6f} "
          f"dtypes {a['out'].dtype}/{b['out'].dtype} -> {'PASS' if ok else 'FAIL'} (gate {args.gate:g})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()