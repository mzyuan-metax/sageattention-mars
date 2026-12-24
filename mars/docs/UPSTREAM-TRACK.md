# UPSTREAM-TRACK — 上游同步追踪

> 官方上游 [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention) 的
> main / tag 新版本追踪。分支策略见 `mars-hpcc-github` §1A：main 跟官方 main
> 基线 + 适配优化；上游 tag 版本分支各自承载该版本适配（tag 分支不自动移植，
> 需用户指明目标 tag）。

## 追踪记录

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-19 | tag v2.0.1（fa1d103） | 初始移植基线：v2.0.1 全量接口面 + 内核重写；上游多出面（varlen/INT4/SM90/bwd/fused）裁剪 | 双轨验证通过（轨 1 53/53 + 轨 2 契约对齐） | main / 2.0.1 |
| 2026-12-25 | 同上（无新上游版本） | 功能测试闭环工程化（runner/契约对照/基准）；无上游内容变更 | runner 全步骤复现通过 | main / 2.0.1 |

## 当前状态

- 移植基线：上游 tag **v2.0.1**（本仓版本分支 `2.0.1` 与 `main` 树等价）。
- 上游 main 追踪：下次上游发版（v2.0.2+）时评估——重点核对量化器接口面
  （per_block_int8 参数）、fp8 模块面、以及上游是否修复/变更 LSE 约定；
  新 tag 分支移植需用户指明目标。

## 候选事项（待用户决策）

- 上游 main 若引入新量化粒度/新路径（如 SageAttention2.1+ 的变更），需重估
  Q 尺度自洽口径与厂商对照网格。
