# AGENTS.md — sageattention-mars

> 面向 AI agent 与开发者：本仓库是什么、怎么构建、怎么验证、移植中发现的厂商参照
> 行为细节与证据、适配清单与已知限制。

## 1. 仓库概述

- **项目**：SageAttention **2.0.1**（量化注意力：QK INT8 量化 + PV FP8/FP16）移植到
- **Mars 版本**：`sageattention2.0.1-hpcc3.10.2.6`。
  **Mars HTHPCC（hpcc）** 栈；上游 [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)
  v2.0.1（fa1d103，Apache-2.0）。
- **目标栈**：Mars HTHPCC，GPU 架构 htcore1000（Mars GPU，64-lane warp、16x16x16
  原生 MMA、64KB smem/block）/ htcore1500；SDK 3.10.2.6 + torch 2.13.1+mars +
  hcTriton 3.6 + Python 3.12。
- **移植参照**：厂商预编 wheel `sageattention-2.0.1+mars3.10.2.6torch2.13`
  （仅作**目标形态参照**，非直接使用物）。本包 Python 接口面与其逐模块一致
  （`sageattn` / `sageattn_varlen` / `sageattn_fp8` / `sage_attn_cuda` 四绑定 /
  `is_htcore1600_built`），原生内核为 htcore 原生重写（非厂商源码）。
- **版本线**：`2.0.1+sageattention2.0.1-hpcc3.10.2.6`（mars 版本标识；`SAGEATTN_LOCAL_VERSION` 可覆盖）。

## 2. 路线决策与证据

**决策：Triton 量化器（hcTriton）+ htcore 原生重写内核（hctlass cute）。**

1. 厂商参照 wheel 解包分析（模块面/符号面）：
   - Python 5 模块（675 行）：量化全部走 Triton（`per_block_int8`、FP8 e4m3 量化器），
     原生扩展仅 4 个绑定（int8-QK/fp16-PV、int8-QK/fp8-PV、fp8-QK/bf16-PV、构建标志）。
   - 原生 `.so` 符号面：`mcSageAttn::Flash_fwd_sage_params` + `run_mha_fwd` +
     `Flash_fwd_kernel_traits<128,{128,64},64,4,...,Arch1000/1500>` + hctlass cute
     模板 + `sage_*_htcore1600_kernel` —— 即厂商基于 FlashAttention-2.6.3-mars 类
     cute 底座 + hctlass 的重写（其 README 自述 "Sage-attention from
     FlashAttention-2(version 2.6.3), based on HPCC toolkit"）。
2. 上游 v2.0.1 kernel 范式勘察：`csrc/qattn/` 为手写 PTX MMA 内核（SM80 32-lane
   warp、16x16x32 int8 MMA / 16x16x16 fp16 MMA、cp.async、swizzled smem），
   与 Mars GPU 执行模型（64-lane warp、16x16x16 MMA、64KB smem）**架构性不兼容**
   （同 flash-moba / block-sparse-attn / flash-attn-3 先例结论）。
3. 量化路径硬件门控实测（Mars GPU，见 §6）：INT8 16x16x16 MMA 内建可用但**非必要**——
   FP16 MMA + FP32 累加对 INT8/e4m3 源给出逐位等价的精确整数收缩（源值在 FP16 中
   精确可表、FP32 累加无舍入），故采用 FP16-MMA 路线（复用已验证的 htcore cute
   范式，零新硬件依赖）。

## 3. 内核设计（csrc/）

- **Tile**：kBlockM=64、kBlockN=64、head_dim=128、4 warps（256 threads，warp 沿 M
  堆叠，每 warp 16 行）；grid = (ceil(Sq/64), Hq, B)。
- **smem**（48KB/block < 64KB 上限）：sQ/sK 为 fp16（INT8/e4m3 源在 gmem→smem 装载时
  精确反量化）、sV 为 PV 计算类型（fp16/bf16）；plain row-major（正确性优先，未用
  swizzle/cp.async 流水线）。
- **QK^T**：SDK cute `HPCC_16x16x16_F32F16F16F32` TiledMMA（4 warps）；INT8 值与全部
  有限 e4m3 值在 fp16 精确可表 → FP32 累加 = 精确整数收缩（与原生 int8-MMA 逐位等价）。
- **尺度消费**（自洽粒度，见 §5/§7「已修复」）：Q 行每 **128 行组**一个尺度（CTA 内
  常量 = `q_scale[b,h,(m_block*64)/128]`；Python 量化器以 BLKQ=128 产出——产出=消费），
  K 列每 **64 列**一个尺度（= `k_scale[b,h,n_block]`）；`sm_scale` 已由 Python 量化器
  烘焙进 Q，内核只乘块尺度。
- **softmax**：FA2 式 online softmax（fp32、exp2 域、two-term 形式防 -inf NaN）；
  行 max/sum 用 `Partialreduce64`（xor 48/32/16，跨共享同一行的 4 个 lane
  {r, r+16, r+32, r+48}）——htcore 16x16 fragment 行分布与 NVIDIA m16n8 不同，
  不能照搬 NVIDIA quad 模式。
- **PV**：P（fp32→fp16/bf16，`convert_layout_acc_Aregs` 在 htcore 为恒等：
  ALayout==CLayout）× V^T（smem 转置视图）→ `acc_o` fp32 累加；FP8-PV 路径在 epilogue
  乘 per-KV-head V 尺度（与参照 "applied during final softmax normalization" 同语义）。
- **causal**：bottom-right 对齐（`j ≤ Sk - Sq + i`），n_block_max 按 FA2 公式收敛；
  K 尾块（j ≥ Sk）无条件屏蔽。
- **LSE**：自然对数 LSE = `m + log2(l)·ln2`，基于**平滑后** logits（不施加 smooth_k
  修正项——参照行为）；全屏蔽行（causal 且 Sk<Sq 的空行）→ LSE=-inf、O=0。
- **GQA**：`kv_head = bidh / (Hq/Hkv)`（要求 Hq % Hkv == 0）。
- **e4m3→fp16 转换**（`sage_utils.h::fp8_e4m3_to_half`）：自带精确实现（含 subnormal
  归一化；bias 7→15；e4m3fn NaN → fp16 NaN）。与 SDK 软件仿真内建
  `__builtin_htc_mma_f32_16x16x16f8_e4m3`（fp8→fp16 + fp16 MMA）同语义。
- **设备门控**（FP8 两绑定）：capability (8,7)/(8,9)（htcore1600 系列）放行，否则抛
  与参照逐字一致的 RuntimeError；`SAGE_ATTN_FORCE_FP8=1` 越过门控（验证钩子，默认关）。
  `is_htcore1600_built()` 恒真（FP8 内核随包编译）。

## 4. 构建与验证命令

```bash
# 编译（cu-bridge 链；环境见 README §2）
export HPCC_PATH=/opt/hpcc CUDA_HOME=$HOME/fa-cudir
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=16 PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
python setup.py bdist_wheel -d dist

# 真卡验证（隔离 venv；torch/triton 经 PYTHONPATH 复用 hpcc torch venv）
export PYTHONPATH=<hpcc-torch-venv>/lib/python3.12/site-packages HPCC_PATH=/opt/hpcc
# 一键 runner（环境探针 + API 面 + 算子网格 + 契约 + FP8 强制 + 厂商对照 + 基准）：
bash mars/tests/run_all.sh --fp8-forced --vendor --bench
# 共享机排队（GPU 锁）+ 分步：
CUDA_VISIBLE_DEVICES=0 python mars/tests/test_sageattn.py                    # 轨 1
SAGE_ATTN_FORCE_FP8=1 CUDA_VISIBLE_DEVICES=0 python mars/tests/test_sageattn.py  # FP8 实测
python mars/tests/api_contracts.py                                           # API 契约
python mars/tests/vendor_contract.py --vendor-python <vendor-venv>/bin/python  # 厂商对照
bash mars/tests/run_oracle_grid.sh                                           # 轨 2（厂商 oracle 全网格）
```

构建注意：htcc 拒绝 `-gencode`/`--expt-relaxed-constexpr`/`--expt-extended-lambda`/
`--use_fast_math`/`--threads`（setup.py 已去除；torch 自动注入的 sm_80 gencode 由
cu-bridge 翻译为 htcore1000 目标）；`ninja` 不在 PATH 时 torch 回落 distutils 串行
编译（可接受）；长构建用 nohup+setsid detach + 日志轮询。

## 5. 厂商参照行为发现（实测证据 — 本移植的语义锚点）

对厂商参照 wheel（Mars GPU 真卡）做语义逆向，以下行为被本包**逐项复刻**：

1. **Q 尺度消费粒度 = 128 行组**（而参照 Python fp16 路径以 BLKQ=64 产出尺度）：
   - 证据：identity-V 探针恢复参照有效 logits（S_v = log(P) + LSE），对 q-block 逐块
     拟合乘性因子：block1/2/3 的因子精确等于 `qs[blk-1]/qs[blk] - 1`（头 0：
     +0.07322 vs 预测 +0.07322；-0.09811 vs -0.09811；头 1：+0.00851 vs +0.00851、
     -0.13999 vs -0.13998）——即参照内核对 Q 行 i 消费 `q_scale[b,h,i/128]`。
   - 对照：上游 v2.0.1 自洽（Python 默认 BLKQ=128 ↔ 内核 CTA_Q=128）；参照把 fp16
     路径 Python 侧改为 BLKQ=64 而内核保持 128 消费 → S>64 时 rows≥64 使用邻块尺度
     （fp8 路径 BLKQ=128 无此问题）。f0542f7 曾复刻该行为（oracle 对齐优先）；
     **后续提交已自洽修复**（Python BLKQ 64→128，产出=消费=128 行组）——方案与
     数据见 §7「已修复」与 §6「修复后复验」。
2. **LSE = 平滑后 logits 的自然对数 LSE，不施加 smooth_k 修正项**：参照 Python 计算
   `lse_correction` 但未使用（应用代码在注释块中）；参照返回值 = logsumexp(Q(K-km)^T)。
   本包一致（验证中 LSE vs 平滑 logits 参考 maxerr ≤1e-6）。
3. **causal = bottom-right 对齐**：Sq=256/Sk=512 causal 下参照输出 vs bottom-right
   参考 0.237（= 量化噪声级）、vs top-left 3.60、vs 无掩码 0.42 → bottom-right。
4. **FP16-PV 路径输出恒为 fp16**（bf16 输入亦然；V 由 Python 转 fp16，输出无回转）。
5. **FP8 路径运行时设备门控**：Mars GPU 上 `sageattn_fp8` → `RuntimeError: FP8 SageAttention
   requires htcore1600`；直调 `sageattn_qk_int8_pv_fp8` → `RuntimeError: INT8 QK + FP8 PV
   scaled attention requires htcore1600`（本包逐字复刻；`is_htcore1600_built()`=True、
   `has_htcore1600_fp8_pv_binding()`=True、Mars GPU capability (8,0) → `sageattn` 派发 fp16
   路径，与参照派发一致）。
6. **GQA**：Hq % Hkv == 0，`kv_head = bidh / (Hq/Hkv)`；参照 HND/NHD 均可用
   （oracle 网格含 GQA 配置对照）。

## 6. 验证结果（Mars GPU 真卡，SDK 3.10.2.6，torch 2.13.0+mars，hcTriton 3.6）

> 以下轨 1/轨 2 各表为 f0542f7 发布态数据（复刻厂商行为的验证）；Q 尺度自洽
> 修复（§7「已修复」）后的全量复验数据见本节末「修复后复验」小节。

### 轨 1：vs torch/fp32 参考（量化语义分层门）

`mars/tests/test_sageattn.py`（门：vs 反量化精确参考 out ≤5e-3、LSE ≤2e-3；vs fp32
精确参考为信息项）：

| 维度 | 覆盖 | 结果 |
|---|---|---|
| INT8-QK+FP16-PV 网格 | 17 配置：fp16/bf16 × causal × smooth_k × GQA(4/4,4/2) × B{1,2,3} × Sq{63,65,127,128,192,256,512} × Sq≠Sk{127/129, 256/512 causal+非causal} × HND/NHD × return_lse | **全 PASS**：out maxerr ≤1.01e-3（门 5e-3），LSE maxerr ≤1e-6（门 2e-3），dtype/LSE 形状断言全过 |
| FP8 默认门控 | Mars GPU 上 sageattn_fp8 抛 htcore1600 门控 | PASS（与参照逐字一致） |
| FP8 量化器 | hcTriton e4m3 量化 round-trip | PASS（maxerr 0.0150，门 0.05 —— e4m3 内禀精度） |
| FP8 强制路径 | SAGE_ATTN_FORCE_FP8=1：sageattn_fp8 + qk_int8_pv_fp8 vs 反量化参考 | **PASS**：sageattn_fp8 maxerr 2.03e-3、qk_int8_pv_fp8 maxerr 2.17e-3（门 3e-2，bf16/fp8-PV 噪声级） |

默认模式 TOTAL 53/53、强制模式 TOTAL 54/54（最终 wheel，md5 5edc2d4b…）。

量化内禀误差（信息项）：随机正态输入下 vs fp32 精确参考 maxerr ~0.1–0.6
（INT8 QK 固有，随 seqlen/causal 变化）——与厂商参照同量级。

### 轨 2：vs 厂商 oracle

`mars/tests/run_oracle_grid.sh`（18 配置，同 seed 同输入，门：out/LSE ≤5e-3 + dtype 一致）：

**实测：18/18 PASS**（`ORACLE_GRID: PASS=18 FAIL=0`）。out maxerr ≤4.9e-4、
LSE maxerr ≤1e-6、输出 dtype 全一致——覆盖 fp16/bf16、causal（含 Sq=256/Sk=512
bottom-right）、GQA（4/2、8/4）、odd seqlen（63/65/127-129/192）、1024×1024 causal、
HND/NHD、smooth_k 开关、return_lse。差异仅为两种独立内核实现的 fp16 舍入噪声。

### 修复后复验（Q 尺度自洽修复提交；Mars GPU 真卡）

针对 §5.1 的自洽修复（Python BLKQ 64→128，内核零行为改动）后的全量复验：

| 项目 | 结果 |
|---|---|
| 轨 1 默认模式 | **53/53 PASS**：17 配置 out maxerr ≤1.153e-3（门 5e-3）、LSE ≤1e-6（门 2e-3）、dtype/LSE 形状断言全过 |
| 轨 1 FP8 强制模式 | **54/54 PASS**：sageattn_fp8 2.034e-3、qk_int8_pv_fp8 2.171e-3（门 3e-2）——与修复前一致（FP8 两路径 BLKQ 本为 128，不受修复影响） |
| stderr 门禁 | 两次运行 stderr 均 0 字节（零 HCR/ht 报错） |
| 轨 2 厂商 oracle | **有意偏离**：PASS=1/18——仅 Sq≤64 配置（63×63）全对齐（out 2.44e-4、LSE 0.0，两种量化粒度产出逐位相同）；其余 17 配置（Sq>64）偏离如下表（gate 5e-3 口径下的 FAIL 即有意偏离的记录） |

轨 2 逐配置偏离（vs 厂商参照，同 seed 同输入；dtype 全配置一致，FP16-PV 路径输出均 fp16）：

| 配置 | out maxerr | LSE maxerr |
|---|---|---|
| 128×128 c0 | 0.178 | 0.243 |
| 256×256 c0 / c1 | 0.087 / 0.143 | 0.179 / 0.205 |
| 512×512 c0 / c1（B2 H8） | 0.340 / 0.353 | 0.496 / 0.505 |
| 256×256 GQA 4/2 c0 / c1 | 0.188 / 0.322 | 0.409 / 0.421 |
| 65×65 causal | 0.248 | 0.567 |
| 127/129 c0 | 0.423 | 0.609 |
| 256/512 c0 / c1 | 0.338 / 0.189 | 0.554 / 0.351 |
| 192×192 c1 smooth=0（B3） | 0.655 | 0.688 |
| 256×256 bf16 c0 / c1 | 0.185 / 0.263 | 0.240 / 0.316 |
| 256×256 NHD c0 | 0.229 | 0.366 |
| 128×128 bf16 NHD c0 smooth=0 | 0.169 | 0.234 |
| 1024×1024 causal | 0.240 | 0.419 |

**偏离归因（双侧参考语义探针，4 配置抽查）**：对每配置分别计算「厂商语义参考」
（BLKQ=64 产出 + 128 行组消费）与「修复后语义参考」（BLKQ=128 产出 = 消费）的
反量化精确参考：厂商输出 vs 厂商语义参考 ≤1.1e-3、本包输出 vs 修复后语义参考
≤1.1e-3（均 fp16 噪声级），且 **本包-厂商偏离 ≈ 两语义参考之差**（256×256 c0：
0.08728 vs 0.08718；512×512 c1：0.35278 vs 0.35284；192×192 c1：0.65479 vs
0.65443；63×63：0.00024 vs 0.00000）——偏离完全且仅由 Q 尺度语义变更产生。
LSE 与 out 同属 Q 尺度面（同一批修正后 logits 的泛函），LSE 的约定/形状/dtype
不变；K 尺度、V 尺度、causal、GQA、设备门控与 FP8 两路径等非 Q 尺度面行为与
修复前一致。

### 硬件门控探针（编译 + 真卡运行）

| 内建 | htcore1000 编译 | Mars GPU 运行 | 结论 |
|---|---|---|---|
| `__builtin_htc_mma_16x16x16i8` | ✅ | ✅（uniform 探针全 16） | Mars GPU 可用（本包未依赖，FP16-MMA 已逐位等价） |
| `__builtin_htc_mma_16x16x32i8` | ❌ htcc: "needs target feature htcore1500\|…\|htcore1600\|…" | — | 1500/1600 世代专属 |
| `__builtin_htc_mma_16x16x32f8`（原始 fp8） | ❌（SDK 头门控 `__HPCC_ARCH__==1600`） | — | htcore1600 专属 |
| `__builtin_htc_mma_f32_16x16x16f8_e4m3`（SDK fp8 仿真） | 软件内建（fp8→fp16 + fp16 MMA） | fp16 MMA 经本包内核实证 | 非 1600 架构的 fp8 等价路径（本包 FP8 内核同语义） |

### stderr 门禁

验证运行 stderr 零 HCR/ht 报错（见运行日志采集）。

### 2026-12-25 复验（功能测试闭环工程化；Mars GPU 真卡，SDK 3.10.2.6，torch 2.13.1+mars，hcTriton 3.6）

一键 runner `mars/tests/run_all.sh --fp8-forced --vendor --bench` 全步骤实跑
（GPU1 + flock 排队；HEAD 树重建 wheel 后安装，env_probe「安装包 == 仓库树」
sha256 门禁 6 文件一致）：

| 步骤 | 结果 | 关键数据 |
|---|---|---|
| env_probe | **7/7 PASS** | 包/仓一致性门禁过；设备 cap=(8,0) warpSize=64 smem 64KB |
| api_surface | **22/22 PASS** | 公开 API/签名/缺省值/4 绑定/模块面全核验 |
| ops_int8_grid（轨 1 默认） | **53/53 PASS** | 17 配置 out maxerr ≤**1.153e-3**（门 5e-3）、LSE ≤**1e-6**（门 2e-3）——与「修复后复验」数据逐位一致 |
| api_contracts | **14/14 PASS** | C1–C12（含 FP8 门控消息、LSE 解析解 zero-Q LSE==log(Sk) maxerr 0.0） |
| ops_fp8_forced（SAGE_ATTN_FORCE_FP8=1） | **54/54 PASS** | sageattn_fp8 2.034e-3、qk_int8_pv_fp8 2.171e-3（门 3e-2）——与历史数据一致 |
| vendor_contract（厂商参照对照） | **A 11/11 + B1 6/6 PASS；B2 5 配置有意偏离** | 见下 |
| bench | **PASS** | 数据入 `mars/PERF.md` + `mars/benchmarks/results-20261224.json` |

**vendor_contract 明细**（vs 厂商参照 wheel，同 seed 同输入）：

- **A API 契约（硬门，11/11）**：版本/模块面（6/6）/公开签名（sageattn、
  varlen、fp8、qk_int8_pv_fp8）/原生绑定名（4）/`is_htcore1600_built`/FP8 两
  门控消息**逐字一致**/varlen NotImplementedError 消息一致。
- **B1 Sq≤64 行为（硬门，6/6）**：out maxerr ≤4.88e-4、LSE maxerr 0.0、dtype
  全一致（63×63 / 64×64 c0/c1 / 32×128 / bf16 64×64 / NHD 64×64 smooth=0）——
  两种量化粒度产出逐位相同，实现差异仅 fp16 舍入噪声。
- **B2 Sq>64 行为（信息项，5 配置）**：有意偏离（Q 尺度自洽修复，§5.1/§7），
  实测数值与「修复后复验」偏离表**逐项一致**（128² c0：0.178/0.243；256² c0：
  0.087/0.179；256² c1：0.143/0.205；127/129：0.423/0.609；256/512 c1：
  0.189/0.351）——偏离面完全可复现，归因证据链闭合。

### 测试覆盖明细（§5A 五类涉及面）

本项目涉及类别 = **算子 + 函数 API**（无 CLI/服务 API/Web UI）：

| 类别 | 清单 | 测试代码 | 覆盖率 |
|---|---|---|---|
| 算子 | `mars/reports/ops-coverage.md`（四态） | `mars/tests/test_sageattn.py`（17 配置网格 53 项 + FP8 强制） | **8/8 = 100%** |
| 函数 API | `mars/reports/api-coverage.md`（四态） | `mars/tests/api_surface.py`（22 项）+ `mars/tests/api_contracts.py`（14 项）+ `mars/tests/vendor_contract.py`（契约对照） | **12/13 = 92.3%**（`sageattn_varlen` 有意裁剪，参照同） |

复现入口：`bash mars/tests/run_all.sh --fp8-forced --vendor --bench`（runner
可复现门禁：本节全部结论由入库 runner 实跑产生；相对路径自检 `$HERE/../..`）。

### 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-25 | 全树红线审计（推送前） | 本仓 main/2.0.1 工作树（含 mars/ 全目录） | **AUDIT PASS**（6 项检查零命中：禁串/CI/运维信息/README GPU 型号/X 系型号全树/README SDK 版本号） | 无命中（X 系型号历史引用已全树泛称化为 Mars GPU；htcore 架构编号按 §0.6 技术口径保留于 AGENTS/源码） | 通过；audit.sh 门禁随每次推送执行 |
| 2026-12-25 | commit 文本审计（--text） | 4 条增量提交信息 | 零命中（无版本号/厂商标识/GPU 型号） | — | 通过 |
| 2026-12-25 | 远端描述回读（--desc） | mzyuan-metax/sageattention-mars | **DESC PASS**（`SageAttention on Mars HTHPCC Platform` 固定模板） | — | 通过 |
| 2026-12-31 | 全树红线审计（推送前，README 对齐） | docs/readme-align-105 工作树 | **AUDIT PASS**（6 项检查零命中） | 真命中 1 处已修：审计记录表内 X 系型号字面量泛称化；另 README 编译节全量 env export 块按 §5.2 精简、概述大段序号化（中英同步） | 通过 |

## 7. 适配清单与已知限制

### 适配清单（相对上游 v2.0.1 / 相对厂商参照）

- Python 层：与厂商参照 wheel 模块面一致（5 模块；`sageattn_varlen` 保持
  NotImplementedError；fp8 模块含 hcTriton e4m3 量化器）。
- 原生层：htcore 原生重写（非上游 PTX 内核直改）：64-lane warp 行归约
  （Partialreduce64 替代 NVIDIA quad 模式）、16x16x16 MMA atom（替代 16x8x16/16x16x32）、
  ALayout==CLayout（PV 的 A 操作数免重排）、plain row-major smem（替代 swizzled+LDSM）、
  无 cp.async（SDK 同步仿真）、`__grid_constant__` 去除（参数按值传递）、
  e4m3→fp16 自带精确转换（含 subnormal）。
- 构建：cu-bridge 链（nvcc→cucc→htcc）、htcc 拒绝选项剔除、本地版本后缀、
  顶层 `sage_attn_cuda` 扩展名（与参照 wheel 布局一致）。
- 未移植（上游多出、参照模块面外）：varlen 内核、per-thread/per-warp 量化粒度、
  INT4、SM90 wgmma/fp8 内核、bwd、fused 内核。

### 已修复（Q 尺度粒度自洽 — 替代原「已知限制 2」）

**缺陷**（§5.1）：fp16 路径 Python 量化器以 BLKQ=64 产出 Q 尺度，而三条绑定共享
的内核模板按 128 行组消费 → Sq>64 时每 128 行组的后 64 行使用邻块尺度（厂商参照
自带的产消不一致；f0542f7 曾复刻，oracle 对齐优先）。

**修复**（采上游 v2.0.1 语义：产出=消费=128 行组）：

- `sageattention/triton/core.py`：`sageattn_qk_int8_pv_fp16` 的 `per_block_int8`
  调用 BLKQ 64→128（上游默认值；两条 FP8 路径本为 128，不动）。
- `sageattention/triton/quant_per_block.py`：`per_block_int8` 的 BLKQ 缺省 64→128
  （防止默认调用再次引入粒度失配）。
- `mars/tests/test_sageattn.py`：反量化精确参考的 Q 产出粒度同步 BLKQ=128（消费
  索引 i//128 不变——内核消费侧未动）。
- `csrc/sage_fwd_kernel.h`：仅注释同步。**内核零行为改动**。

**为什么选「产出对齐 128」而非「消费对齐 64」**：消费粒度硬编码在三绑定共享的
内核模板里，且两条 FP8 绑定的 Python 侧本就以 128 产出（其尺度张量仅
ceil(Sq/128) 项）——若内核改按 64 行消费，FP8 路径将越界读尺度（索引可达
ceil(Sq/64)-1），须按实例化模板化粒度，改动面与回归风险更大，且偏离上游语义。
产出侧对齐则内核零改动、全包三种路径在 128 粒度上内部自洽，同时恢复上游 v2.0.1
默认（BLKQ=128 ↔ 内核 CTA 级 128 行组消费）与厂商内核侧的消费语义。

**与厂商参照的有意偏离**：fp16 路径 Sq>64 时输出/LSE 与厂商参照不同（厂商带
邻块尺度效应）——这是修复的预期结果，非回归。偏离幅度与归因证据见 §6
「修复后复验」。Sq≤64 时两种量化粒度产出逐位相同 → 与厂商参照全对齐（63×63
配置 oracle 实测 PASS）。其余面（dtype/LSE 约定与形状/K 尺度/V 尺度/causal/
GQA/设备门控/FP8 两路径）行为不变。

### 已知限制

1. **FP8 路径设备门控**：Mars GPU 上 FP8-PV/全 FP8 绑定运行时拒绝（htcore1600 专属，
   与参照一致）；内核已编译，`SAGE_ATTN_FORCE_FP8=1` 可实测（emulated 路径，
   数值语义 = htcore1600 硬件 fp8 MMA 的 fp32-累加等价）。
2. `sageattn_varlen` 未实现（参照同）。
3. head_dim=128 固定；仅前向；NHD 内部布局（HND 在 Python 边界转置，参照同）。
4. 性能未调优：smem 48KB/block、无 cp.async/双缓冲、标量 gmem 装载、无 split-KV
   （长序列低并行度）；正确性优先。
5. bf16 输入经 fp16-PV 路径输出 fp16（参照同；bf16 原生输出仅全 FP8 路径，
   该路径 Mars GPU 门控）。

## 8. 工具链缺口速查（本包实测）

- htcc 无 `__grid_constant__`（参数传值）；`-gencode`/`--expt-*`/`--use_fast_math` 拒绝。
- SDK cute 无 `make_gather_tensor`/`IndexedGather`（本包未用到 gather）。
- LDSM 仿真仅服务 64-lane warp 的 lane<32 → smem 拷贝用 DefaultCopy（本包同）。
- `hctlass/arch/hpcc_fp8_tmp.h` 头链在直接包含时触发 SDK 头自身的 `__half` 比较二义
  （common/hpcc_fp8_impl.hpp）——本包不依赖该头（自带 e4m3 转换）。
- hcTriton 3.6：e4m3（tl.float8e4nv）存储/读取、fp32 块内 amax 正常；bf16 tile tl.sum
  类操作有已知失败先例（本包量化器全部 fp32 累加，规避）。

## License

Apache-2.0（继承上游 thu-ml/SageAttention v2.0.1）。