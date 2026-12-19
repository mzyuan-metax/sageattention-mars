# sageattention-mars

## 概述

SageAttention 是量化注意力库（QK INT8 量化 + PV FP8/FP16 路径），在控制精度损失的前提下加速注意力计算。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 SageAttention 算法与接口面，原生内核面向 Mars GPU 执行模型原生重写（非上游 PTX 内核直改），量化器走 hcTriton，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)（Apache-2.0）。
> **Mars 版本**：`sageattention2.0.1-hpcc3.10.2.6` ——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 量化注意力主路径：INT8 QK 量化 + FP16 PV（hcTriton per-block INT8 量化器 + 原生重写内核）
- Python 接口面与参照一致：`sageattn` / `sageattn_fp8` 及原生绑定
- fp16 / bf16 输入；causal（bottom-right 对齐）；smooth_k；GQA（Hq % Hkv == 0）；HND / NHD 布局；return_lse；odd seqlen（真卡网格覆盖）
- head_dim=128
- FP8 路径：hcTriton e4m3 量化器（round-trip 验证）；运行时设备门控（仅对应世代 GPU 放行，与参照行为逐字一致；`SAGE_ATTN_FORCE_FP8=1` 可强制实测，数值语义为硬件 fp8 MMA 的 fp32-累加等价）
- LSE = 平滑后 logits 的自然对数 LSE（不施加 smooth_k 修正项，与参照一致）

**不支持 / 已知限制**：
- `sageattn_varlen` 未实现（NotImplementedError；参照同）
- head_dim=128 固定；仅前向
- bf16 输入经 FP16-PV 路径输出 fp16（参照同）
- 性能未调优（无 cp.async/双缓冲/split-KV，正确性优先；长序列低并行度）
- 未移植：varlen 内核、per-thread/per-warp 量化粒度、INT4、新一代架构 wgmma/fp8 内核、bwd、fused 内核

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.0.1 | 当前基线：INT8-QK + FP16-PV 主路径 + FP8 路径（设备门控），真卡验证通过 |
| `2.0.1` | 2.0.1 | 2.0.1 版本分支 |

## 编译

前置条件：HPCC SDK + cu-bridge 编译器包装（`nvcc→cucc→htcc`）+ hpcc 平台 torch（运行需 triton；htcc 拒绝选项已在 setup.py 剔除）。

```bash
python setup.py bdist_wheel -d dist
pip install --no-index --no-deps dist/sageattention-*.whl
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
CUDA_VISIBLE_DEVICES=0 python tests/test_sageattn.py
SAGE_ATTN_FORCE_FP8=1 CUDA_VISIBLE_DEVICES=0 python tests/test_sageattn.py   # FP8 路径强制实测
```

测试条件：Mars GPU 真卡；INT8-QK 量化注意力主路径输出与反量化精确参考在 fp16 计算噪声级内一致（fp16/bf16 × causal × smooth_k × GQA × odd seqlen 测试网格全部通过）；逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行

```python
from sageattention import sageattn, sageattn_fp8
```

- Demo 案例：`tests/test_sageattn.py`（量化语义分层验证，兼作用法示例）
- 模型：注意力算子库；模型级验证未单独记录，详见 [AGENTS.md](AGENTS.md)
- 算子性能：性能未调优（正确性优先）；验证数据与有意偏离记录见 [AGENTS.md](AGENTS.md)

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0，继承上游 thu-ml/SageAttention）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
