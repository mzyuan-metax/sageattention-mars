# PROMPT — sageattention-mars 完整移植与验证提示词

> 本文件是根目录 README「提示词」节的完整版（结构化文档）。精简可复制版见
> README；约束与过程细节见根目录 AGENTS.md 与 `mars/QUICK_START.md`。

## 任务定义

将上游 [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)（量化注意力：
QK INT8 量化 + PV FP8/FP16 路径）移植到 Mars HTHPCC（hpcc）栈：保持算法与公开
接口面，原生内核面向 Mars GPU 执行模型原生重写，量化器走 hcTriton，在真实
Mars GPU 上完成编译与功能验证。

## 关键约束（移植前必读）

1. **上游内核不可直改**：上游 `csrc/qattn/` 为手写 PTX MMA 内核（SM80 32-lane
   warp、16x16x32 int8 MMA、cp.async、swizzled smem），与 Mars GPU 执行模型
   （64-lane warp、16x16x16 MMA、64KB smem/block）**架构性不兼容**——必须按
   htcore cute 范式原生重写（先例：flash-moba / block-sparse-attn / flash-attn-3）。
2. **量化路线**：INT8 量化走 FP16-MMA + FP32 累加的**精确整数收缩**路线
   （INT8/e4m3 源值在 fp16 精确可表、FP32 累加无舍入 → 与原生 int8-MMA 逐位
   等价），零新硬件依赖；INT8 16x16x16 MMA 内建可用但非必要。
3. **编译链**：cu-bridge（nvcc→cucc→htcc）；htcc 拒绝 `-gencode` /
   `--expt-relaxed-constexpr` / `--expt-extended-lambda` / `--use_fast_math` /
   `--threads`（构建脚本须剔除；torch 自动注入的 sm_80 gencode 由 cu-bridge
   翻译）。`HPCC_PATH` 必须先于 `import torch`。
4. **接口面锚点**：Python 模块面与目标参照 wheel 逐模块一致（`sageattn` /
   `sageattn_varlen` / `sageattn_fp8` / 原生四绑定 / `is_htcore1600_built`）；
   行为语义以参照 wheel 实测逆向为锚（LSE 约定、causal 对齐、输出 dtype、
   设备门控消息逐字一致）。
5. **量化粒度自洽**：Q 尺度产出（Python 量化器 BLKQ）与消费（内核 128 行组）
   必须同粒度（产出=消费=128 行组）；K 列每 64 列一个尺度。
6. **验证双轨**：vs torch/fp32 参考（量化语义分层门：反量化精确参考 out ≤5e-3、
   LSE ≤2e-3）+ vs 目标参照 oracle（API 契约 + 行为对照；参照自带的产消不一致
   若被修复，偏离须归因记录）。
7. **编译运行一律真机**；共享机 GPU 排队（ht-smi 查空闲 + flock）；长构建
   nohup+setsid detach + 轮询；编译限核（taskset + nice + MAX_JOBS）。

## 执行步骤

### 阶段 1：勘察与路线决策

```text
1. 解包参照 wheel：Python 模块面 / 原生 .so 符号面 / 构建标志。
2. 勘察上游 csrc/ 内核范式 → 判定可移植性（PTX/warp 语义/内存模型对照）。
3. 硬件门控探针：目标架构 MMA 内建可用性（int8/fp8 各世代）→ 定量化收缩路线。
4. 产出路线决策 + 证据链（入 AGENTS.md）。
```

### 阶段 2：移植实现

```text
1. Python 层：接口面与参照逐模块对齐（sage_attn_interface / fp8 / triton 量化器）。
2. 原生层：htcore cute 重写（TiledMMA 16x16x16 atom、64-lane warp 行归约、
   FA2 式 online softmax、bottom-right causal、per-block 量化尺度消费）。
3. 构建：setup.py（cu-bridge 链、htcc 拒绝选项剔除、扩展名与参照布局一致）。
4. e4m3→fp16 精确转换（含 subnormal 归一化；不依赖 SDK 问题头链）。
```

### 阶段 3：真卡验证（功能测试闭环）

```text
1. 离线构建 wheel（限核、detach、轮询）。
2. 隔离 venv 安装；env_probe 核验「安装包 == 仓库树」。
3. 算子网格：fp16/bf16 × causal × smooth_k × GQA × odd seqlen × Sq≠Sk ×
   HND/NHD × return_lse（vs 反量化精确参考）。
4. FP8 路径：默认设备门控（消息逐字对照）+ 强制路径实测（vs 反量化参考）。
5. 量化器：hcTriton per-block INT8 / e4m3 round-trip。
6. API 契约：输入校验错误类型、varlen NotImplementedError、LSE 形状/dtype/约定。
7. 参照对照：API 契约（签名/绑定/门控消息）+ 行为网格（Sq≤64 硬门；
   修复面偏离归因）。
8. 一键 runner 入库（mars/tests/run_all.sh）并实跑复现。
```

### 阶段 4：性能与收尾

```text
1. 性能基准：vs 平台栈 FP16 注意力路径（同 shape/dtype/卡）+ SDPA 参考；
   如实记录量化注意力收益/代价（基线不是上限；未调优项写明）。
2. 文档：README（中英双版十节）/ AGENTS / mars/（QUICK_START/ENV/PERF/docs/
   reports/samples/PROMPT/requirements/scripts）。
3. 红线审计（全树禁串 / GPU 型号泛称 / README 禁 SDK 版本号）→ 提交推送。
```

## 验收标准

- [ ] 安装包与仓库树逐文件一致（env_probe 门禁）
- [ ] 算子网格全 PASS（out ≤5e-3 / LSE ≤2e-3 门）
- [ ] FP8 门控消息与参照逐字一致；强制路径数值在 bf16/fp8-PV 噪声级
- [ ] API 契约全项（错误类型 / varlen / LSE / 绑定面）
- [ ] 参照对照：契约全对齐；Sq≤64 行为对齐；有意偏离有归因证据
- [ ] runner 一键复现（相对路径自检；宣称与实跑一致）
- [ ] 审计 PASS；文档十节齐；性能台账如实（含未调优声明）
