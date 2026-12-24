# samples/ — Demo 案例总述

> 一案例一文件夹：可运行入口 + 真实运行结果 + 案例 README。全部案例在 Mars GPU
> 真卡实测可复现。环境口径见 `mars/ENV.md` / `mars/QUICK_START.md`。

## 案例清单

| 案例 | 说明 | 运行方式 |
|---|---|---|
| [quickstart_attention/](quickstart_attention/) | 最小量化注意力案例：主路径 + causal/LSE + SDPA 对照 + NHD 布局 | `HPCC_PATH=/opt/hpcc python mars/samples/quickstart_attention/run_demo.py` |

## 运行前提

- Mars GPU 真卡 + HTHPCC SDK + hpcc 平台 torch/triton（PYTHONPATH 注入，见 ENV.md）；
- 本仓 wheel 已安装（`pip install --no-index --no-deps dist/sageattention-*.whl`）。
