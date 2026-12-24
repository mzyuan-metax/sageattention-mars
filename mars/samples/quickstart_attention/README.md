# quickstart_attention — 最小量化注意力案例

## 是什么

sageattention-mars 的最小可运行入口：INT8-QK 量化 + FP16-PV 主路径的前向调用、
causal 变体与 LSE 契约、与 torch SDPA（FP16 精确参考）的数值对照、HND/NHD 布局
等价性。

## 怎么跑

```bash
# 真卡（环境口径见 mars/ENV.md / mars/QUICK_START.md）
export HPCC_PATH=/opt/hpcc
export PYTHONPATH=<hpcc-torch-venv>/lib/python3.12/site-packages
CUDA_VISIBLE_DEVICES=0 python run_demo.py
```

## 预期输出

```
device: Mars GPU cap=(8, 0)
[1] sageattn(HND fp16): out.shape=(1, 8, 512, 128) dtype=torch.float16
[2] causal: out=(1, 8, 512, 128) lse=(1, 8, 512) lse.dtype=torch.float32 (fp32 [B,H,S] 契约)
[3] vs SDPA(fp16) maxerr=0.xxxx（INT8-QK 量化内禀误差，预期 ~0.01–0.6 量级）
[4] NHD vs HND maxdiff=0.000000（布局转置等价）

DEMO: PASS
```

说明：

- `[3]` 的误差是 **INT8 量化的内禀误差**（信息项），不是回归——量化注意力的
  价值主张是在该误差级下换取显存/带宽/吞吐收益；精确语义验证见
  `mars/tests/test_sageattn.py`（vs 反量化精确参考，门 5e-3）。
- `results/run_output.log` 为一次真机运行的真实输出记录。
