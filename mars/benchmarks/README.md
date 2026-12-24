# benchmarks/ — 性能基准原始数据

> 脚本：`mars/tests/bench_attention.py`（vs FA2 Mars 构建 + SDPA，同 shape/
> dtype/卡/输入；warmup 3 + 计时 10 轮中位）。口径与结论台账：`mars/PERF.md`。
> 设备字段记录泛称 + capability 元组（产品型号标识不入库，红线口径）。

## 数据文件

| 文件 | 日期 | 环境 | 说明 |
|---|---|---|---|
| `results-20261224.json` | 2026-12-24 | SDK 3.10.2.6 / torch 2.13.1+mars / hcTriton 3.6 / GPU1 钉卡 | 首基线：6 配置 × 3 实现（sageattn / flash_attn 2.6.3 / SDPA）+ 量化误差信息项 |

## 复现

```bash
export HPCC_PATH=/opt/hpcc
export PYTHONPATH=<hpcc-torch-venv>/lib/python3.12/site-packages
python mars/tests/bench_attention.py --out mars/benchmarks/results-$(date +%Y%m%d).json
```

后续任何优化提交须复跑并新增数据文件 + 更新 PERF.md 台账（优化前/后对照）。
