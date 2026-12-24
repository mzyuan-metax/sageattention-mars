# 算子覆盖率清单 — sageattention-mars（四态）

> 覆盖类别：**算子**（sageattn 量化注意力内核 + 量化器内核）。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）；「初判不支持」不计入分母。
> 验证环境：Mars GPU 真卡（htcore1000），SDK 3.10.2.6，torch 2.13.1+mars，
> hcTriton 3.6。复现：`bash mars/tests/run_all.sh --fp8-forced`。
> 逐项数据与方法：根目录 AGENTS.md §6；明细脚本：`mars/tests/`。

**算子覆盖率：8/8 = 100%**（支持 8 + 转支持 0 + 不支持 0）

## 支持（✅ 8 项）

| # | 算子/内核 | 说明 | 验证方式/结果 |
|---|---|---|---|
| 1 | INT8-QK + FP16-PV 注意力内核（`qk_int8_sv_f16_accum_f32_attn`） | 主路径：per-block INT8 量化 QK + FP16 PV（FP32 累加）；htcore cute 原生重写（16x16x16 MMA、64-lane warp、Partialreduce64 行归约、bottom-right causal） | 17 配置网格全 PASS：out maxerr ≤1.153e-3（门 5e-3）、LSE ≤1e-6（门 2e-3）、dtype/LSE 形状断言全过（`test_sageattn.py` 轨 1，53/53） |
| 2 | INT8-QK + FP8-PV 注意力内核（`qk_int8_p_fp8_v_fp8_scaled_attn`） | htcore1600 世代路径：per-KV-head V 尺度（epilogue 消费）；设备门控与参照逐字一致 | 默认门控 PASS（消息逐字一致）；强制路径 PASS：maxerr 2.171e-3（门 3e-2，bf16/fp8-PV 噪声级） |
| 3 | FP8-QK + BF16-PV 注意力内核（`qk_fp8_sv_bf16_accum_f32_attn`） | 全 FP8 路径（e4m3 QK + bf16 PV）；设备门控同参照 | 默认门控 PASS；强制路径 PASS：maxerr 2.034e-3（门 3e-2） |
| 4 | per-block INT8 量化器（hcTriton `per_block_int8`） | Q 每 128 行组 / K 每 64 列一个尺度；sm_scale 烘焙进 Q；fp32 amax | 轨 1 网格内隐式全验证（量化→反量化参考链路）；BLKQ 产出=消费自洽（128 行组） |
| 5 | e4m3 per-block 量化器（hcTriton `_quantize`） | FP8-QK 路径 Q（BLK=128，multiplier=sm_scale）/K（BLK=64） | round-trip PASS：maxerr 0.0150（门 0.05，e4m3 内禀精度） |
| 6 | e4m3 per-head 量化器（hcTriton `_quantize_per_head`） | FP8-PV 路径 V（每 KV head 一个尺度，两阶段 amax 归约） | FP8-PV 强制路径内验证（maxerr 2.171e-3 含 V 量化误差） |
| 7 | e4m3→fp16 精确转换（内核内建 `fp8_e4m3_to_half`） | 含 subnormal 归一化；bias 7→15；NaN 语义 | FP8 强制路径数值 PASS 实证（与 SDK 软件仿真内建同语义） |
| 8 | online softmax + LSE 内核语义（FA2 式，exp2 域 two-term） | LSE = 平滑后 logits 自然对数 LSE（不施加 smooth_k 修正——参照行为）；全屏蔽行 LSE=-inf/O=0 | LSE vs 参考 ≤1e-6（17 配置）；zero-Q 解析解 LSE==log(Sk) maxerr 0.0（`api_contracts.py` C12c） |

## 不支持（❌）

（无——本清单只列移植范围内算子；范围外能力见下表「有意裁剪」与 reports/api-coverage.md）

## 有意裁剪（参照模块面外，上游多出面——不计入覆盖率分母）

| 项 | 原因 |
|---|---|
| varlen 内核 | 参照模块面外；`sageattn_varlen` 保持 NotImplementedError（参照同） |
| per-thread / per-warp 量化粒度 | 参照模块面外（上游 v2.0.1 有，参照 wheel 未含） |
| INT4 量化注意力 | 参照模块面外 |
| SM90 wgmma/fp8 内核、bwd、fused 内核 | 上游多出/参照未含；架构性不兼容面同 §AGENTS §2 |

## 初判不支持（⏳ 待深挖）

（无）

## 转支持（⬆️）

（无——FP8 两路径为设备门控而非移植缺口：内核随包编译，门控行为与参照一致，
`SAGE_ATTN_FORCE_FP8=1` 可实测 emulated 路径；详见 KNOWN-ISSUES KI-SA-01）
