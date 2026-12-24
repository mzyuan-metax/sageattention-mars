# QUICK_START — sageattention-mars 编译 / 验证 / 运行

> 根目录 README 的「编译」「验证」「运行」三节只保留可复制代码块；完整步骤、
> 注意事项与排错在本文件。环境口径见 [ENV.md](ENV.md)。

## 1. 编译（离线真卡机）

前置：HTHPCC SDK（`/opt/hpcc`）+ cu-bridge 编译链（nvcc→cucc→htcc）+ hpcc 平台
torch（构建期 import torch）。htcc 拒绝的 nvcc 选项（`-gencode` / `--expt-*` /
`--use_fast_math` / `--threads`）已在 `setup.py` 剔除；torch 自动注入的 sm_80
gencode 由 cu-bridge 翻译为 htcore1000 目标。

```bash
cd sageattention-mars
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir        # cu-bridge 包装目录（nvcc/gnu → cucc → htcc）
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$HOME/fa-venv/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=8
export PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages

# 限核编译（共享机纪律）；长构建建议 nohup+setsid detach + 日志轮询
taskset -c 0-7 nice -n 10 python setup.py bdist_wheel -d dist
```

产物：`dist/sageattention-2.0.1+sageattention2.0.1-hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
（本地版本段可用 `SAGEATTN_LOCAL_VERSION` 覆盖）。

安装：

```bash
pip install --no-index --no-deps --force-reinstall dist/sageattention-*.whl
```

构建注意：

- `ninja` 不在 PATH 时 torch 回落 distutils 串行编译（可接受，更慢）。
- 三个内核实例（int8-fp16 / int8-fp8v / fp8-bf16）各编译一次，全量构建约
  10–30 分钟（限核 8 Jobs）；增量构建复用 `build/` 缓存。
- 编译报错先查 htcc 拒绝选项清单（AGENTS.md §4/§8）。

## 2. 验证（真卡功能测试）

一键 runner（推荐；`HPCC_PATH` 自动 export，相对路径自检）：

```bash
# 共享机排队（GPU 锁）+ 全量步骤（含 FP8 强制路径、厂商对照、性能基准）
flock -w 7200 /home/test/.gpu-test.lock env \
  CUDA_VISIBLE_DEVICES=1 \
  PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages \
  HPCC_PATH=/opt/hpcc \
  SAGE_PY=$HOME/venv-sage/bin/python \
  SAGE_VENDOR_PY=$HOME/venv-sage-vendor/bin/python \
  bash mars/tests/run_all.sh --fp8-forced --vendor --bench
```

分步运行（调试用）：

```bash
export HPCC_PATH=/opt/hpcc PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages
PY=$HOME/venv-sage/bin/python
CUDA_VISIBLE_DEVICES=1 $PY mars/tests/env_probe.py        # 环境 + 包/仓一致性
CUDA_VISIBLE_DEVICES=1 $PY mars/tests/api_surface.py      # API 面 + 签名 + 绑定
CUDA_VISIBLE_DEVICES=1 $PY mars/tests/test_sageattn.py    # 算子网格（轨 1，53 项）
CUDA_VISIBLE_DEVICES=1 $PY mars/tests/api_contracts.py    # API 契约（14 项）
SAGE_ATTN_FORCE_FP8=1 CUDA_VISIBLE_DEVICES=1 $PY mars/tests/test_sageattn.py  # FP8 强制（54 项）
$PY mars/tests/vendor_contract.py --vendor-python $HOME/venv-sage-vendor/bin/python  # 厂商对照
$PY mars/tests/bench_attention.py --out mars/benchmarks/results-$(date +%Y%m%d).json  # 性能
```

判读：

- 轨 1 门：vs 反量化精确参考 out ≤5e-3、LSE ≤2e-3（fp16 计算噪声级）；
  vs fp32 精确参考为信息项（INT8 QK 内禀量化误差 ~0.01–0.6）。
- FP8 默认门控：非 htcore1600 设备上 `sageattn_fp8` 必须抛
  `RuntimeError: ... requires htcore1600`（与参照逐字一致）。
- 厂商对照：Sq≤64 配置硬门（≤5e-3 + dtype 一致）；Sq>64 配置为**有意偏离**
  （Q 尺度自洽修复，AGENTS.md §5.1/§7），信息项记录。
- runner 任一步 FAIL → 退出码非 0；逐步骤输出见日志。

## 3. 运行（Demo）

```python
import torch
from sageattention import sageattn

# HND 布局 [B, H, S, 128]，fp16/bf16
q = torch.randn(1, 8, 1024, 128, dtype=torch.float16, device="cuda")
k = torch.randn(1, 8, 1024, 128, dtype=torch.float16, device="cuda")
v = torch.randn(1, 8, 1024, 128, dtype=torch.float16, device="cuda")
out = sageattn(q, k, v, is_causal=False)          # 或 tensor_layout="NHD"
```

可运行案例见 `mars/samples/`（一案例一文件夹，含入口与真实运行结果）。

## 4. 排错

| 现象 | 处置 |
|---|---|
| `import torch` 失败 | PYTHONPATH 未指向 hpcc torch venv（见 ENV.md） |
| `libhtomp.so` 加载失败 | `LD_LIBRARY_PATH` 补 `/opt/hpcc/htgpu_llvm/lib` 与 SDK 库路径 |
| 队列创建挂起（`htkwCreateQueueBlock ... timeout`） | 目标卡有外部负载 → 排队等待，勿抢卡 |
| htcc 编译超时 | `HTCC_TOOLCHAIN_PROGRAM_TIMEOUT` 调大（当前 1200s） |
| FP8 路径报 htcore1600 门控 | 预期行为（设备门控）；实测加 `SAGE_ATTN_FORCE_FP8=1` |
| 厂商对照 Sq>64 配置超差 | 预期行为（有意偏离，Q 尺度自洽修复）；Sq≤64 必须对齐 |
