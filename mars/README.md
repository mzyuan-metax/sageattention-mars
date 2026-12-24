# mars/ — sageattention-mars 移植工程目录

本目录集中存放 SageAttention → Mars HTHPCC 移植过程中新增的全部项目文件
（上游源码树保持原始结构不动，见仓库根目录）。

## 子目录与文件职责

| 路径 | 职责 |
|---|---|
| `README.orig.md` | 上游 README 备份（thu-ml/SageAttention v2.0.1 原样，未改动） |
| `QUICK_START.md` | 详细编译 / 验证 / 运行步骤（根目录 README 只留可复制代码块） |
| `ENV.md` | 真机环境快照（SDK / 驱动 / 工具链 / venv / 依赖来源；无内网信息） |
| `PERF.md` | 性能基准与优化台账（SDK 同口径基线、实测绝对值、优化空间评估） |
| `PROMPT.md` | 完整移植/验证提示词（结构化文档；根目录 README「提示词」节为精简版） |
| `requirements.txt` | 本项目新增依赖的精确版本锁定（单一事实源；上游 setup.py 依赖清单保留原位） |
| `docs/` | 项目文档：逐项清单、PORT-HISTORY、KNOWN-ISSUES、PORT-DIFF、UPSTREAM-TRACK |
| `reports/` | 测试覆盖率清单（四态：支持 / 不支持 / 初判不支持 / 转支持） |
| `benchmarks/` | 性能基准脚本调用说明与原始结果数据（JSON） |
| `samples/` | Demo 案例（一案例一文件夹：入口 + 结果 + 案例 README） |
| `tests/` | 功能测试代码（`run_all.sh` 一键运行；可复现，相对路径自检） |
| `scripts/` | `install_deps.sh`（离线感知依赖安装）等辅助脚本 |

## 与仓库根目录 README / AGENTS.md 的分工

- **根目录 `README.md` / `README_CN.md`**：面向用户的门面（十节结构：概述/特性/功能/
  提示词/编译/验证/运行/Requirements/Release/免责声明），只放重要内容与可复制代码块。
- **根目录 `AGENTS.md`**：面向 agent/开发者——约束、条件、过程描述、验证数据、
  已知限制、审计记录（mars 版本标识与 SDK 版本号的仓内唯一载体）。
- **本目录**：工程化资产——可复现测试、文档台账、性能数据、依赖锁定、demo。

## 维护技能（本地技能，不随仓推送）

本目录的维护遵循以下技能规范：

- `mars-hpcc-github` —— 目录结构 / README / AGENTS / 测试报告 / 发布规范（总规范）
- `mars-hpcc-offline-build` —— 离线真卡编译运行方法论
- `mars-hpcc-audit` —— 红线审计与门禁
- `mars-hpcc-sageattention` —— 本项目专属（路线决策、厂商参照行为、验证口径）
- `mars-hpcc-gpu-specs` / `mars-hpcc-dev-cpp` / `mars-hpcc-dev-frameworks` ——
  平台底座（GPU 规格 / 设备端 C++ / hcTriton）
