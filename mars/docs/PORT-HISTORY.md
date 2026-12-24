# PORT-HISTORY — sageattention-mars 版本移植记录

## 版本移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-19 | thu-ml/SageAttention v2.0.1（fa1d103） | 3.10.2.6 | 路线决策（hcTriton 量化器 + htcore 原生重写内核）；上游 SM80 PTX 内核架构性不兼容 → cute 底座重写（64-lane warp / 16x16x16 MMA / Partialreduce64 行归约 / bottom-right causal）；cu-bridge 构建链；FP16-MMA+FP32 累加精确整数收缩路线（INT8 量化零新硬件依赖） | 无（正确性优先，未调优：smem 48KB/block、无 cp.async/双缓冲、标量 gmem 装载、无 split-KV） | 轨 1 53/53（out ≤1.153e-3 门 5e-3、LSE ≤1e-6 门 2e-3）；FP8 强制 54/54；厂商对照 Sq≤64 对齐、Sq>64 有意偏离（Q 尺度自洽修复，双侧语义参考归因） | main / 2.0.1 / tag v2.0.1 |
| 2026-12-20 | 同上 | 3.10.2.6 | Q 尺度粒度自洽修复（Python BLKQ 64→128，产出=消费；内核零行为改动；替代厂商参照自带的产消不一致） | 同上 | 修复后全量复验：轨 1 53/53、FP8 强制 54/54、stderr 门禁 0 字节；厂商 oracle PASS=1/18（仅 Sq≤64 全对齐，其余为预期偏离） | main / 2.0.1 |
| 2026-12-25 | 同上（树等价：main == 2.0.1） | 3.10.2.6 | 功能测试闭环工程化：mars/tests/ 一键 runner（env_probe 包/仓一致性门禁 + api_surface 22 项 + 算子网格 + api_contracts 14 项 + FP8 强制 + 厂商契约对照 + 性能基准）；setup.py 版本行规范化（mars 版本标识为默认）；X 系型号全树泛称化 | 性能基线建立：vs FA2 Mars 构建 + SDPA（同 shape/dtype/卡，如实记录量化注意力收益/代价） | 全步骤实跑复现（runner 门禁）：详见 AGENTS.md §6「2026-12-25 复验」 | main / 2.0.1 |

## 转支持记录

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （无）—— 本项目无「初判不支持→转支持」项；FP8 两路径为**设备门控**（htcore1600 世代专属，参照同），非移植缺口：内核随包编译，`SAGE_ATTN_FORCE_FP8=1` 可在非 1600 卡实测 emulated 路径（数值语义 = 硬件 fp8 MMA 的 fp32-累加等价） | — | — | — | — | — | — |

## 反哺去向

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-25 | ① 项目技能 | `mars-hpcc-sageattention` | 功能测试闭环口径（runner 六步骤 + env_probe 包/仓一致性门禁 + 厂商契约对照分层门）；Q 尺度自洽修复后的对照口径（Sq≤64 硬门 / Sq>64 有意偏离归因）；INT8 量化收缩路线验证结论固化 |
| 2026-12-25 | ② 平台技能 | `mars-hpcc-dev-cpp` / `mars-hpcc-gpu-specs` | hctlass cute 重写口径补充：htcore 16x16 fragment 行分布与 NVIDIA m16n8 不同 → 行归约须 Partialreduce64（xor 48/32/16 跨 4 lane），不能照搬 NVIDIA quad 模式；ALayout==CLayout（PV 的 A 操作数免重排）；FP16-MMA+FP32 累加对 INT8/e4m3 源的精确整数收缩（跨项目复用候选：flash-moba / block-sparse-attn 同族路线） |
| 2026-12-25 | ③ 项目规范技能 | `mars-hpcc-github` | env_probe「安装包 == 仓库树」一致性门禁模式（stale-install 检测，可推广到全部扩展类移植仓）；厂商契约对照的分层门口径（API 契约硬门 + 行为按语义面分硬门/信息项） |

（技能稿：`/home/yuanmingzhuo/dsh-space/sage-mars-work/skill-update-SKILL.md`；双写由 lead 执行）
