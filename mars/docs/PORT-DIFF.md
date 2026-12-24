# PORT-DIFF — sageattention-mars 相对上游 / 相对参照的差异清单

> 人可读的移植差异清单，便于复盘与向上游回馈。语义锚点与实测证据见根目录
> AGENTS.md §2/§3/§5。

## 1. 相对上游 thu-ml/SageAttention v2.0.1

### 1.1 内核层（架构性重写，非直改）

上游 `csrc/qattn/` 为手写 PTX MMA 内核，与 Mars GPU 执行模型架构性不兼容
（同 flash-moba / block-sparse-attn / flash-attn-3 先例结论）：

| 维度 | 上游 v2.0.1 | 本包（htcore 原生重写） |
|---|---|---|
| warp 模型 | SM80 32-lane | 64-lane（warpSize=64 实测） |
| QK MMA | int8 16x16x32 PTX mma | FP16 16x16x16 cute TiledMMA（`HPCC_16x16x16_F32F16F16F32`）+ FP32 累加 = 精确整数收缩（与 int8-MMA 逐位等价；INT8 16x16x16 内建可用但非必要） |
| PV MMA | fp16 16x16x16 | 同 atom；`convert_layout_acc_Aregs` 在 htcore 为恒等（ALayout==CLayout，A 操作数免重排） |
| 行归约 | NVIDIA quad 模式（shfl 蝶形） | `Partialreduce64`（xor 48/32/16，跨共享同一行的 4 个 lane {r,r+16,r+32,r+48}）——htcore 16x16 fragment 行分布与 NVIDIA m16n8 不同，不能照搬 |
| smem | swizzled + LDSM + cp.async 流水线 | plain row-major + DefaultCopy（无 cp.async，SDK 同步仿真）；48KB/block < 64KB 上限 |
| 内核参数 | `__grid_constant__` | 按值传递（htcc 无 `__grid_constant__`） |
| Tile | kBlockM/N=128/64 类 | kBlockM=64、kBlockN=64、head_dim=128、4 warps（256 threads，warp 沿 M 堆叠） |
| e4m3→fp16 | （硬件路径） | 自带精确实现 `sage_utils.h::fp8_e4m3_to_half`（含 subnormal 归一化；bias 7→15；e4m3fn NaN→fp16 NaN；不依赖 SDK 问题头链） |

### 1.2 Python 层

| 项 | 上游 v2.0.1 | 本包 |
|---|---|---|
| 接口面 | `sageattn` / `sageattn_qk_int8_pv_fp16_cuda` / `sageattn_qk_int8_pv_fp8_cuda` / `sageattn_qk_int8_pv_fp16_triton` / `sageattn_qk_int8_pv_fp8_triton` / `sageattn_varlen` 等 | 与参照 wheel 模块面一致：`sageattn` / `sageattn_varlen`（NotImplementedError）/ `sageattn_fp8` / triton 层 `sageattn_qk_int8_pv_fp16` / `sageattn_qk_int8_pv_fp8` / `has_htcore1600_fp8_pv_binding` |
| Q 量化粒度 | BLKQ=128（产出）↔ CTA_Q=128（消费），自洽 | 同上游自洽语义（BLKQ=128 产出 = 128 行组消费）；**区别于厂商参照**（参照 fp16 路径 BLKQ=64 产/128 消费不一致，本包修复——AGENTS.md §5.1/§7） |
| HND 处理 | 内核双布局 | NHD 内部布局，HND 在 Python 边界转置（参照同） |
| fp32 输入 | triton 路径接受 | 公共入口拒 fp32（ValueError，参照同） |

### 1.3 构建层

- cu-bridge 链（nvcc→cucc→htcc）；htcc 拒绝选项剔除（`-gencode`/`--expt-*`/
  `--use_fast_math`/`--threads`）；
- 扩展名 `sage_attn_cuda`（顶层，与参照 wheel 布局一致）；
- 本地版本段 = mars 版本标识（`SAGEATTN_LOCAL_VERSION` 可覆盖）；
- 上游 `assets/`、`bench/`、`example/` 未随仓（非参照模块面；文档/基准由
  `mars/` 承载）。

### 1.4 未移植（上游多出、参照模块面外）

varlen 内核、per-thread/per-warp 量化粒度、INT4、SM90 wgmma/fp8 内核、bwd、
fused 内核。

## 2. 相对厂商参照 wheel（目标形态参照）

**一致面**（逐项复刻，实测锚点）：

- Python 模块面（5 模块）与公开 API 签名；原生四绑定名 + `is_htcore1600_built`；
- LSE 约定：平滑后 logits 的自然对数 LSE，不施加 smooth_k 修正项；
- causal = bottom-right 对齐（Sq=256/Sk=512 判别式实测）；
- FP16-PV 路径输出恒 fp16（bf16 输入亦然）；
- FP8 两路径运行时设备门控（消息逐字一致）；
- GQA：Hq % Hkv == 0，`kv_head = bidh / (Hq/Hkv)`；HND/NHD 均可用；
- Sq≤64 行为对齐（两种量化粒度产出逐位相同，out 噪声级 ≤5e-3 实测）。

**有意偏离面**（修复参照缺陷，归因证据在案）：

- fp16 路径 Sq>64：参照产消不一致（BLKQ=64 产/128 消费 → rows≥64 用邻块尺度）；
  本包自洽（BLKQ=128 产=消费）。偏离幅度与双侧语义参考归因见 AGENTS.md §6
  「修复后复验」。

**实现差异面**（独立重写，非厂商源码）：

- 原生内核为 htcore cute 原生重写（厂商为 FA2.6.3-mars 类 cute 底座 + hctlass
  重写，符号面 `Flash_fwd_kernel_traits<...,Arch1000/1500>` 等）；本包 tile
  配置（64×64/4 warps）、smem 布局、归约实现均独立——Sq≤64 对齐证明语义等价，
  Sq>64 差异全部归因 Q 尺度语义（非实现噪声）。
