# 函数 API 覆盖率清单 — sageattention-mars（四态）

> 覆盖类别：**函数 API**（sageattention 公开接口面 + 原生绑定，模块面与参照
> wheel 逐模块一致）。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）；「初判不支持」不计入分母。
> 验证环境：Mars GPU 真卡，SDK 3.10.2.6。复现：`bash mars/tests/run_all.sh --vendor`。
> 测试代码：`mars/tests/api_surface.py`（22 项）+ `mars/tests/api_contracts.py`
> （14 项）+ `mars/tests/vendor_contract.py`（契约对照）；逐项数据：AGENTS.md §6。

**函数 API 覆盖率：12/13 = 92.3%**（支持 12 + 转支持 0 + 不支持 1）

## 支持（✅ 12 项）

| # | API | 说明 | 验证方式/结果 |
|---|---|---|---|
| 1 | `sageattention.sageattn` | 主派发器：HND/NHD × causal × sm_scale × smooth_k × return_lse；按设备世代派发 FP8-PV/FP16-PV 路径 | 17 配置网格（轨 1）+ 契约 C1–C7/C12；签名/默认值核验（api_surface） |
| 2 | `sageattention.sageattn_fp8` | 全 FP8 路径入口（BF16 NHD）；设备门控 + 强制路径 | 门控消息逐字一致（C8/参照 A5）；强制路径 maxerr 2.034e-3（门 3e-2） |
| 3 | `sageattention.triton.core.sageattn_qk_int8_pv_fp16` | INT8-QK + FP16-PV triton 层（NHD-only） | 轨 1 网格全 PASS；C11（NHD-only 契约） |
| 4 | `sageattention.triton.core.sageattn_qk_int8_pv_fp8` | INT8-QK + FP8-PV triton 层（含 LSE 修正项） | 门控消息逐字一致（C9/A5b）；强制路径 maxerr 2.171e-3 |
| 5 | `sageattention.triton.core.has_htcore1600_fp8_pv_binding` | 构建标志探测（FP8 内核随包编译 → 恒真） | api_surface 核验（True） |
| 6 | `sageattention.triton.quant_per_block.per_block_int8` | per-block INT8 量化器入口（BLKQ=128/BLKK=64 缺省自洽） | 签名/缺省核验；轨 1 网格隐式全验证 |
| 7 | `sageattention.fp8._quantize` | e4m3 per-block 量化器（hcTriton） | round-trip maxerr 0.0150（门 0.05） |
| 8 | `sageattention.fp8._quantize_per_head` | e4m3 per-head 量化器（hcTriton 两阶段归约） | FP8-PV 强制路径内验证 |
| 9 | `sage_attn_cuda.qk_int8_sv_f16_accum_f32_attn` | 原生绑定 1（INT8-QK+FP16-PV） | 轨 1 网格；绑定名/签名对照（A4） |
| 10 | `sage_attn_cuda.qk_int8_p_fp8_v_fp8_scaled_attn` | 原生绑定 2（INT8-QK+FP8-PV，门控） | 门控/强制双态；绑定名对照 |
| 11 | `sage_attn_cuda.qk_fp8_sv_bf16_accum_f32_attn` | 原生绑定 3（FP8-QK+BF16-PV，门控） | 门控/强制双态；绑定名对照 |
| 12 | `sage_attn_cuda.is_htcore1600_built` | 原生绑定 4（构建标志） | 恒真核验；参照一致（A4b） |

## 不支持（❌ 1 项）

| # | API | 不支持原因 |
|---|---|---|
| 1 | `sageattention.sageattn_varlen` | **有意裁剪**：varlen 注意力未实现（参照 wheel 同样保持 NotImplementedError——本包复刻该契约，消息经参照对照核验）；上游 varlen 内核在参照模块面外，未移植。调用方需求走批量拆分（逐序列 sageattn）或专项仓 |

## 初判不支持（⏳ 待深挖）

（无）

## 转支持（⬆️）

（无）

## 契约面附注（api_contracts.py 14 项全 PASS）

- 输入校验错误类型：C1 layout / C2 rank / C3 head_dim / C4 dtype / C5 GQA 整除 /
  C6 K/V 形状（均 ValueError，消息与派发层一致）
- C7 varlen NotImplementedError（契约复刻）
- C8/C9 FP8 设备门控消息（与参照逐字一致）
- C10 fp8 入口 BF16-only；C11 triton fp16 路径 NHD-only（AssertionError）
- C12 LSE 契约：fp32 [B,Hq,Sq]、return_lse 不扰动 out（逐位 determinism）、
  zero-Q 解析解 LSE==log(Sk)（maxerr 0.0）
