# PERF.md — sageattention-mars 性能基准与优化台账

> 口径：Mars GPU 真卡（GPU1，钉卡），SDK 3.10.2.6，torch 2.13.1+mars，
> hcTriton 3.6；warmup 3 + 计时 10 轮取中位；FLOPs 约定 4·B·H·Sq·Sk·D
> （非 causal）/ 2·…（causal）。原始数据：`mars/benchmarks/results-*.json`。
> 复现：`python mars/tests/bench_attention.py --out mars/benchmarks/results-<date>.json`。

## 1. 第一基线（SDK 同口径）与实测绝对值

基线 = 平台栈 FP16 注意力路径在**同 shape/dtype/卡/输入**下的实测：

- **flash_attn（FlashAttention-2 Mars 构建）**——平台栈 FP16 flash attention
  内核库（本仓 bench 环境内直接可导入的同口径基线）；
- **torch SDPA**——FP16 稠密参考路径（本栈 math 后端为受支持路径）。

HCFLASH（libhcFlashAttn.so，FA3 路线）为 SDK 原生注意力库的另一参照
（独立 venv 环境，本 bench 未并进程对照；其量级见 flash-attn-3 相关台账）。

### 实测（2026-12-24，GPU1，fp16，B1/B2 H8 D128）

| 配置 | sageattn（本包，INT8-QK+FP16-PV） | flash_attn（FA2 Mars） | SDPA | 量化误差 vs FA2（信息项） |
|---|---|---|---|---|
| 512² 非causal | 0.593 ms / 1.81 TFLOPS | 0.059 ms / 18.08 TFLOPS | 0.065 ms / 16.57 TFLOPS | 0.0093 |
| 512² causal | 0.679 ms / 0.79 TFLOPS | 0.059 ms / 9.08 TFLOPS | 0.064 ms / 8.41 TFLOPS | 0.0378 |
| 1024² 非causal | 1.455 ms / 2.95 TFLOPS | 0.089 ms / 48.06 TFLOPS | 0.094 ms / 45.57 TFLOPS | 0.0059 |
| 1024² causal | 1.131 ms / 1.90 TFLOPS | 0.089 ms / 24.03 TFLOPS | 0.094 ms / 22.80 TFLOPS | 0.0393 |
| 2048² 非causal | 3.399 ms / 5.05 TFLOPS | 0.462 ms / 37.22 TFLOPS | 0.454 ms / 37.88 TFLOPS | 0.0054 |
| B2 1024² 非causal | 2.056 ms / 4.18 TFLOPS | 0.136 ms / 63.21 TFLOPS | 0.140 ms / 61.19 TFLOPS | 0.0076 |

### 结论（如实）

1. **量化注意力 vs FP16 注意力：本包无速度优势**——sageattn（正确性优先的
   首版实现）比 FA2 Mars 慢 **7–30×**（0.79–5.05 vs 9–63 TFLOPS）。这是如实
   记录：本包的价值主张在量化语义/接口面兼容与精度-速度权衡的量化路径本身，
   不在首版性能。
2. FA2 Mars 达 FP16 峰值（240 TFLOPS）的 4–26%；SDPA 与本栈 FA2 同量级。
3. 量化内禀误差（vs FA2，fp16 随机输入 maxerr）0.005–0.039——causal 配置略高
   （边缘行量化尺度效应），与轨 1 的 vs fp32 精确参考量级一致。
4. 长序列（2048）并行度低：grid = ceil(S/64)×H×B，无 split-KV——sageattn 在
   2048² 仅 5 TFLOPS（FA2 同形状 37 TFLOPS 且仍在上升区）。

## 2. 基线不是上限：优化空间评估

对齐/超过 SDK 基线**不是性能终点**。本包当前实现的已识别优化空间（按预期收益
排序；均为平台已验证模式的迁移，未在本轮落地——正确性优先的首版范围外）：

| # | 优化项 | 依托平台特性/先例 | 预期 | 状态 |
|---|---|---|---|---|
| 1 | tile 64×64 → 128×64（config selector + per-shape 表） | host dispatch 调优模式（注意力库实测前向峰值 +38%） | 高 | 待做 |
| 2 | cp.async / 双缓冲 smem 流水线（当前标量 gmem 装载、无重叠） | SDK memcpy_async + FA2 流水线范式 | 高 | 待做 |
| 3 | grid 维度顺序调优 | host dispatch 模式（均值 +9% 实测先例） | 中 | 待做 |
| 4 | split-KV（长序列并行度） | FA2 split-KV 范式（注意 htcore1000 num_splits>1 的 ATU trap 判据——须先探针） | 中（长序列） | 待做（带门控探针） |
| 5 | swizzled smem 布局（bank conflict） | FA2 swizzle 范式（当前 plain row-major 正确性优先） | 中 | 待做 |
| 6 | INT8 16x16x16 MMA 原生路径（当前 FP16-MMA 精确收缩） | 硬件内建可用（AGENTS §6 探针实证）；逐位等价故收益主要在指令数/吞吐而非数值 | 低-中 | 待评估 |

**回退条件**：任一优化项若破坏「vs 反量化精确参考 out ≤5e-3」分层门或厂商
对照 Sq≤64 对齐，立即回退并记录。

## 3. 平台特性性能优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应技能/提交 |
|---|---|---|---|---|---|---|
| （本轮无性能优化提交——功能测试闭环轮；上表为已识别优化空间登记） | — | — | — | — | — | — |

## 4. 测量条件备注

- 钉卡：CUDA_VISIBLE_DEVICES=1（测前 ht-smi Process 段确认空闲）；共享机 flock
  排队（/home/test/.gpu-test.lock）。
- 单进程内 sageattn + flash_attn + SDPA 三实现对照（同输入同 stream）；
  flash_attn 2.6.3+torch2.13 经 PYTHONPATH 注入。
- 数据非调优态：任何后续优化须复跑本基准并更新本台账（优化前/后对照）。
