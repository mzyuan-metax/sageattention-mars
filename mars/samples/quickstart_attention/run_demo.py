"""quickstart_attention — sageattention-mars 最小可运行案例。

演示：
  1. sageattn 主路径（INT8-QK 量化 + FP16-PV，HND fp16）
  2. causal 变体 + return_lse
  3. 与 torch SDPA（FP16 精确参考）的数值对照（量化内禀误差信息项）
  4. 输出 dtype / LSE 形状契约

运行（真卡，见 mars/QUICK_START.md 环境口径）：
    HPCC_PATH=/opt/hpcc CUDA_VISIBLE_DEVICES=0 python run_demo.py
"""
import os
import sys

import torch

# HPCC_PATH 必须先于 import torch（自动 export，缺省 /opt/hpcc）
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

from sageattention import sageattn  # noqa: E402

D = 128
B, H, S = 1, 8, 512


def main():
    assert torch.cuda.is_available(), "Mars GPU required"
    # 泛称输出（产品型号标识不入仓——红线口径）
    print(f"device: Mars GPU cap={torch.cuda.get_device_capability(0)}")

    torch.manual_seed(42)
    q = torch.randn(B, H, S, D, dtype=torch.float16, device="cuda")
    k = torch.randn(B, H, S, D, dtype=torch.float16, device="cuda")
    v = torch.randn(B, H, S, D, dtype=torch.float16, device="cuda")

    # 1. 主路径（非 causal）
    out = sageattn(q, k, v, is_causal=False)
    print(f"[1] sageattn(HND fp16): out.shape={tuple(out.shape)} dtype={out.dtype}")

    # 2. causal + LSE
    out_c, lse = sageattn(q, k, v, is_causal=True, return_lse=True)
    print(f"[2] causal: out={tuple(out_c.shape)} lse={tuple(lse.shape)} "
          f"lse.dtype={lse.dtype} (fp32 [B,H,S] 契约)")

    # 3. vs SDPA FP16 精确参考（量化内禀误差——信息项，非回归门）
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
    err = (out.float() - ref.float()).abs().max().item()
    print(f"[3] vs SDPA(fp16) maxerr={err:.4f}（INT8-QK 量化内禀误差，预期 ~0.01–0.6 量级）")

    # 4. NHD 布局
    qN, kN, vN = (t.transpose(1, 2).contiguous() for t in (q, k, v))
    out_nhd = sageattn(qN, kN, vN, tensor_layout="NHD", is_causal=False)
    diff = (out_nhd.transpose(1, 2) - out).abs().max().item()
    print(f"[4] NHD vs HND maxdiff={diff:.6f}（布局转置等价）")

    ok = (out.dtype == torch.float16 and lse.dtype == torch.float32
          and lse.shape == (B, H, S) and err < 1.0)
    print(f"\nDEMO: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
