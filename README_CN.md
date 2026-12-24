# sageattention-mars

[English](README.md)

## 1. 概述

SageAttention 是量化注意力库（QK INT8 量化 + PV FP8/FP16 路径），在控制精度损失
的前提下加速注意力计算。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持算法与
公开接口面，原生内核面向 Mars GPU 执行模型原生重写（非上游 PTX 内核直改），
量化器走 hcTriton，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)
> （Apache-2.0）。

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 2.0.1 | `main`（默认）/ `2.0.1` | 真卡验证通过 | INT8-QK + FP16-PV 主路径 + FP8 路径（设备门控）；htcore 原生重写内核；功能测试闭环（算子 8/8、API 12/13） |

## 2. 特性

**支持**：

- 量化注意力主路径：INT8 QK 量化 + FP16 PV（hcTriton per-block INT8 量化器 +
  原生重写内核）
- Python 接口面与参照一致：`sageattn` / `sageattn_fp8` 及原生绑定
- fp16 / bf16 输入；causal（bottom-right 对齐）；smooth_k；GQA（Hq % Hkv == 0）；
  HND / NHD 布局；return_lse；odd seqlen（真卡网格覆盖）
- head_dim=128
- FP8 路径：hcTriton e4m3 量化器（round-trip 验证）；运行时设备门控（仅对应
  世代 GPU 放行，与参照行为逐字一致；`SAGE_ATTN_FORCE_FP8=1` 可强制实测，数值
  语义为硬件 fp8 MMA 的 fp32-累加等价）
- LSE = 平滑后 logits 的自然对数 LSE（不施加 smooth_k 修正项，与参照一致）

**不支持 / 已知限制**：

- `sageattn_varlen` 未实现（NotImplementedError；参照同）
- head_dim=128 固定；仅前向
- bf16 输入经 FP16-PV 路径输出 fp16（参照同）
- 性能未调优（无 cp.async/双缓冲/split-KV，正确性优先；长序列低并行度）
- 未移植：varlen 内核、per-thread/per-warp 量化粒度、INT4、新一代架构
  wgmma/fp8 内核、bwd、fused 内核

## 3. 功能

- 量化注意力前向（INT8-QK + FP16-PV 主路径；INT8-QK + FP8-PV 与 FP8-QK +
  BF16-PV 路径带设备门控）
- Q/K per-block INT8 量化，尺度粒度自洽（Q 每 128 行组一个尺度 = 内核消费粒度；
  K 每 64 列一个尺度）
- online softmax 注意力 + 自然对数 LSE 输出（Ring-Attention 就绪）
- GQA 支持；HND/NHD 布局在 Python 边界归一化
- 测试覆盖（清单：[mars/reports/](mars/reports/)，可复现 runner：
  [mars/tests/run_all.sh](mars/tests/run_all.sh)）：
  - 算子：8/8 用例通过，覆盖率 100%（INT8-QK+FP16-PV 内核网格 53/53 项、FP8
    门控/强制路径、hcTriton 量化器）
  - 函数 API：12/13 支持，支持率 92.3%（`sageattn_varlen` 有意裁剪，参照同）

## 4. 提示词

```text
将 SageAttention（thu-ml/SageAttention）移植到 Mars HTHPCC：保持算法与公开
API 面；原生内核面向 Mars GPU 执行模型（64-lane warp、16x16x16 MMA）原生重写；
量化器走 hcTriton；INT8 QK 走 FP16-MMA + FP32 累加精确整数收缩路线；真卡上
vs 反量化精确参考（out ≤ 5e-3）与参照 wheel 契约双轨验证；交付 mars/tests/
一键可复现测试 runner。
```

完整版与约束：[mars/PROMPT.md](mars/PROMPT.md)

## 5. 编译

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir   # cu-bridge 包装目录（nvcc -> cucc -> htcc）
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

# 一键 runner（环境探针 + API 面 + 算子网格 + 契约 + FP8 强制路径 +
# 厂商契约对照 + 性能基准）
bash mars/tests/run_all.sh --fp8-forced --vendor --bench

# 分步
python mars/tests/test_sageattn.py                                # 算子网格（53 项）
SAGE_ATTN_FORCE_FP8=1 python mars/tests/test_sageattn.py          # FP8 强制路径（54 项）
python mars/tests/api_contracts.py                                 # API 契约（14 项）
```

测试条件：Mars GPU 真卡；INT8-QK 量化注意力输出与反量化精确参考在 fp16 计算
噪声级内一致（fp16/bf16 × causal × smooth_k × GQA × odd seqlen 网格全过）。
逐项数据：[AGENTS.md](AGENTS.md)；详细验证用法：[mars/QUICK_START.md](mars/QUICK_START.md)。

## 7. 运行（Demo）

```python
import torch
from sageattention import sageattn

q = torch.randn(1, 8, 1024, 128, dtype=torch.float16, device="cuda")
k = torch.randn(1, 8, 1024, 128, dtype=torch.float16, device="cuda")
v = torch.randn(1, 8, 1024, 128, dtype=torch.float16, device="cuda")
out = sageattn(q, k, v, is_causal=False)   # HND [B, H, S, 128]；或 tensor_layout="NHD"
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
