# KNOWN-ISSUES — sageattention-mars 已知问题与规避

> 能力缺口（「不支持」项）见 `mars/reports/` 四态清单；本文件集中记录运行/构建/
> 数值面的已知问题与规避。状态：待深挖 / 已规避 / 已转支持 / 上游缺陷。

## KI-SA-01 FP8 路径设备门控（非缺口，参照一致行为）

- **现象**：非 htcore1600 设备（capability 非 (8,7)/(8,9)）上 `sageattn_fp8` 与
  `sageattn_qk_int8_pv_fp8` 抛 `RuntimeError: ... requires htcore1600`。
- **根因**：FP8-PV/全 FP8 的内核数值语义按 htcore1600 硬件 fp8 MMA 定义；参照
  wheel 同样门控（本包逐字复刻，含消息文本）。
- **规避**：目标行为即门控本身（与参照一致）；验证/实测加 `SAGE_ATTN_FORCE_FP8=1`
  走 emulated 路径（e4m3→fp16 精确转换 + FP16-MMA+FP32 累加，数值语义 = 硬件
  fp8 MMA 的 fp32-累加等价）。
- **影响版本**：全部。**状态**：已规避（验证钩子），门控行为本身是契约。

## KI-SA-02 fp16-PV 路径 Sq>64 与厂商参照的有意偏离

- **现象**：fp16 路径 Sq>64 时本包输出/LSE 与厂商参照不同（out maxerr 0.087–0.655）。
- **根因**：厂商参照自带产消不一致（Python BLKQ=64 产出 vs 内核 128 行组消费 →
  rows≥64 使用邻块尺度）；本包修复为自洽（产出=消费=128 行组，采上游 v2.0.1
  语义）。偏离完全且仅由 Q 尺度语义变更产生（双侧语义参考探针归因，AGENTS.md §6）。
- **规避**：无需规避——这是修复的预期结果，非回归。对照口径：Sq≤64 全对齐
  （硬门），Sq>64 信息项记录。
- **影响版本**：2026-12-20 修复起全部。**状态**：已解决（有意偏离，归因证据在案）。

## KI-SA-03 bf16 输入经 fp16-PV 路径输出 fp16

- **现象**：bf16 Q/K/V 输入 → 输出 dtype 为 fp16（非 bf16）。
- **根因**：参照行为（V 由 Python 转 fp16，输出无回转）；bf16 原生输出仅全 FP8
  路径（该路径受 KI-SA-01 门控）。本包逐字复刻参照。
- **规避**：调用方如需 bf16 输出自行 `.to(torch.bfloat16)`（注意引入一次舍入）。
- **影响版本**：全部。**状态**：已规避（参照一致行为）。

## KI-SA-04 head_dim 固定 128 / 仅前向 / NHD 内部布局

- **现象**：head_dim≠128 抛 ValueError；无 bwd/varlen/fused 内核；HND 在 Python
  边界转置为 NHD。
- **根因**：移植范围与参照模块面一致（参照同）；上游多出的 varlen/per-thread/
  per-warp/INT4/SM90/bwd/fused 未移植（参照模块面外）。
- **规避**：上游能力需求走对应专项仓；本包聚焦 v2.0.1 参照面。
- **影响版本**：全部。**状态**：有意裁剪（清单见 reports/）。

## KI-SA-05 性能未调优（正确性优先）

- **现象**：长序列（≥2048）低并行度；相对平台栈 FP16 注意力路径无速度优势
  （见 `mars/PERF.md` 实测）。
- **根因**：smem 48KB/block、plain row-major（无 swizzle/cp.async 流水线）、
  标量 gmem 装载、无 split-KV——首版正确性优先实现。
- **规避**：速度敏感场景用平台栈 FP16 注意力路径；本包价值在量化语义/接口面
  兼容与精度-速度权衡的量化路径。优化空间评估见 PERF.md「基线不是上限」节。
- **影响版本**：全部。**状态**：待深挖（优化台账见 PERF.md）。

## KI-SA-06 hcTriton bf16 tile tl.sum 类操作已知失败先例

- **现象**：hcTriton 3.6 对 bf16 tile 的 `tl.sum` 类 lowering 有失败先例
  （跨项目：flash-linear-attention 等）。
- **根因**：平台编译器缺口（MLIR→LLIR 翻译层）。
- **规避**：本包量化器全部 fp32 累加（amax/均值计算先 `.to(tl.float32)`），
  实测 e4m3/int8 量化器 round-trip 正常。
- **影响版本**：平台级（非本包缺陷）。**状态**：已规避。

## 构建期工具链缺口（速查，详见 AGENTS.md §8）

| 缺口 | 影响 | 规避 |
|---|---|---|
| htcc 无 `__grid_constant__` | 内核参数传递 | 参数按值传递 |
| htcc 拒绝 `-gencode`/`--expt-*`/`--use_fast_math`/`--threads` | 构建选项 | setup.py 已剔除 |
| SDK cute 无 `make_gather_tensor`/`IndexedGather` | gather 类内核 | 本包未用到 |
| LDSM 仿真仅 lane<32 | smem 拷贝 | DefaultCopy |
| `hctlass/arch/hpcc_fp8_tmp.h` 头链 `__half` 二义 | 直接包含失败 | 自带 e4m3 转换，不依赖该头 |
