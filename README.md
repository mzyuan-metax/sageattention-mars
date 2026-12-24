# sageattention-mars

[中文版](README_CN.md)

## 1. 概述

SageAttention is a quantized attention library (INT8-quantized QK + FP8/FP16 PV
paths) that accelerates attention computation while controlling accuracy loss.
This repository is its source port to the Mars HTHPCC (hpcc) stack: the
algorithm and public interface surface are preserved, the native kernels are
rewritten natively for the Mars GPU execution model (not a direct port of the
upstream PTX kernels), the quantizers run on hcTriton, and the build and
functional verification are completed on real Mars GPUs.

> Upstream source: [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)
> (Apache-2.0).

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 2.0.1 | `main`（默认）/ `2.0.1` | 真卡验证通过 | INT8-QK + FP16-PV 主路径 + FP8 路径（设备门控）；htcore 原生重写内核；功能测试闭环（算子 8/8、API 12/13） |

## 2. 特性

**支持**：

- 量化注意力主路径：INT8 QK quantization + FP16 PV（hcTriton per-block INT8
  quantizer + natively rewritten kernels）
- Python interface surface identical to the reference layout: `sageattn` /
  `sageattn_fp8` and the native bindings
- fp16 / bf16 inputs; causal (bottom-right aligned); smooth_k; GQA
  (Hq % Hkv == 0); HND / NHD layouts; return_lse; odd seqlens (real-card grid
  coverage)
- head_dim=128
- FP8 paths: hcTriton e4m3 quantizers (round-trip verified); runtime device
  gating (only the corresponding GPU generation passes, byte-identical to the
  reference behavior; `SAGE_ATTN_FORCE_FP8=1` forces execution for verification,
  numeric semantics = fp32-accumulation equivalent of the hardware fp8 MMA)
- LSE = natural-log LSE of the smoothed logits (no smooth_k correction term,
  matching the reference)

**不支持 / 已知限制**：

- `sageattn_varlen` not implemented (NotImplementedError; same as reference)
- head_dim=128 fixed; forward only
- bf16 inputs go through the FP16-PV path and produce fp16 output (same as
  reference)
- performance not tuned (no cp.async/double-buffering/split-KV; correctness
  first; low parallelism on long sequences)
- not ported: varlen kernels, per-thread/per-warp quantization granularity,
  INT4, next-generation-arch wgmma/fp8 kernels, backward, fused kernels

## 3. 功能

- Quantized attention forward (INT8-QK + FP16-PV main path; INT8-QK + FP8-PV
  and FP8-QK + BF16-PV paths with device gating)
- Per-block INT8 quantization of Q/K with self-consistent scale granularity
  (one Q scale per 128-row group = kernel consumption granularity; one K scale
  per 64-column group)
- Online-softmax attention with natural-log LSE output (Ring-Attention-ready)
- GQA support; HND/NHD layout normalization at the Python boundary
- Test coverage (details: [mars/reports/](mars/reports/), reproducible runner:
  [mars/tests/run_all.sh](mars/tests/run_all.sh)):
  - 算子 (operators): 8/8 cases pass, coverage 100% (INT8-QK+FP16-PV kernel
    grid 53/53 checks, FP8 gated/forced paths, hcTriton quantizers)
  - 函数 API (function API): 12/13 supported, 92.3% (`sageattn_varlen`
    intentionally cropped, same as reference)

## 4. 提示词

```text
Port SageAttention (thu-ml/SageAttention) to Mars HTHPCC: keep the algorithm
and public API surface; rewrite the native kernels for the Mars GPU execution
model (64-lane warp, 16x16x16 MMA); quantizers on hcTriton; INT8 QK via
FP16-MMA + FP32-accumulation exact integer contraction; verify on real Mars
GPUs against dequantized exact references (out <= 5e-3) and the reference
wheel contract; deliver a one-click reproducible test runner under mars/tests/.
```

完整版与约束：[mars/PROMPT.md](mars/PROMPT.md)

## 5. 编译

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir   # cu-bridge wrapper dir (nvcc -> cucc -> htcc)
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=8
export PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages

python setup.py bdist_wheel -d dist
pip install --no-index --no-deps dist/sageattention-*.whl
```

详细编译步骤与环境：[mars/QUICK_START.md](mars/QUICK_START.md)；依赖见第 8 节。

## 6. 验证

```bash
export HPCC_PATH=/opt/hpcc
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages

# one-click runner (env probe + API surface + operator grid + contracts
#  + FP8 forced paths + vendor contract comparison + benchmark)
bash mars/tests/run_all.sh --fp8-forced --vendor --bench

# individual steps
python mars/tests/test_sageattn.py                                # operator grid (53 checks)
SAGE_ATTN_FORCE_FP8=1 python mars/tests/test_sageattn.py          # FP8 forced paths (54 checks)
python mars/tests/api_contracts.py                                 # API contracts (14 checks)
```

测试条件：Mars GPU 真卡；INT8-QK quantized attention output matches the
dequantized exact reference within fp16 compute noise (fp16/bf16 × causal ×
smooth_k × GQA × odd-seqlen grid, all pass). Per-item data: [AGENTS.md](AGENTS.md);
detailed verification usage: [mars/QUICK_START.md](mars/QUICK_START.md).

## 7. 运行（Demo）

```python
import torch
from sageattention import sageattn

q = torch.randn(1, 8, 1024, 128, dtype=torch.float16, device="cuda")
k = torch.randn(1, 8, 1024, 128, dtype=torch.float16, device="cuda")
v = torch.randn(1, 8, 1024, 128, dtype=torch.float16, device="cuda")
out = sageattn(q, k, v, is_causal=False)   # HND [B, H, S, 128]; or tensor_layout="NHD"
```

Demo 案例清单：[mars/samples/README.md](mars/samples/README.md)；详细运行说明：
[mars/QUICK_START.md](mars/QUICK_START.md)。

## 8. Requirements

- **硬件**：Mars GPU
- **软件门槛**：HTHPCC SDK ≥ 3.10.2（驱动 + SDK + cu-bridge 编译链）
- **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch (hcPyTorch) | 2.13 | 平台栈，经 PYTHONPATH 注入 |
| triton (hcTriton) | 3.6 | 量化器编译运行 |
| flash-attn | 2.6.3 | 可选：性能基准的 FP16 注意力对照 |

精确版本锁定：[mars/requirements.txt](mars/requirements.txt)；依赖安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0，继承上游 thu-ml/SageAttention）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
