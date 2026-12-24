# ENV.md — 真机环境快照（sageattention-mars）

> 离线真卡机环境口径（air-gapped）。本文件记环境事实；约束、踩坑与过程见根目录
> AGENTS.md。不含内网 IP / 凭据。

## 硬件

| 项 | 值 |
|---|---|
| GPU | Mars GPU ×2（htcore1000 架构；64-lane warp、16x16x16 原生 MMA、64KB smem/block、104 SM） |
| 显存 | 64 GB HBM2e / 卡 |
| CPU | 128 核（编译任务按工作区纪律限核 `taskset -c 0-7 nice -n 10`） |

## 软件栈

| 组件 | 版本 | 位置/来源 |
|---|---|---|
| HTHPCC SDK | 3.10.2.6 | `/opt/hpcc` |
| 内核驱动 / ht-smi | 3.100.2（BIOS 1.38.5.0） | 系统 |
| cu-bridge | SDK 自带（`/opt/hpcc/tools/cu-bridge`，`cucc`/`gnu`） + 用户侧 nvcc/gnu 包装目录 `~/fa-cudir/bin` | SDK 工具链 |
| Python | 3.12.11（`/opt/conda` 基座） | venv 基座 |
| torch（hcPyTorch） | 2.13.1+torch2.13.1-hpcc3.10.2.6 | `~/fa-venv/lib/python3.12/site-packages`（经 PYTHONPATH 复用） |
| triton（hcTriton） | 3.6.0+mars3.10.2.6 | 同上 |
| flash_attn（FA2 Mars 构建，性能基线用） | 2.6.3+torch2.13 | 同上 |
| ninja | 1.13.2 | `~/fa-venv/bin` |
| gcc | 11.4.0（Ubuntu 22.04） | 系统（host 侧 C++） |

## Python 环境布局

| venv | 用途 | 说明 |
|---|---|---|
| `~/venv-sage` | 本包（移植构建）运行环境 | `--system-site-packages`（基座 /opt/conda）；安装本仓 wheel `sageattention-2.0.1+sageattention2.0.1-hpcc3.10.2.6`；torch/triton 经 `PYTHONPATH=~/fa-venv/lib/python3.12/site-packages` 注入 |
| `~/venv-sage-vendor` | 厂商参照 wheel 环境 | 预编 wheel `sageattention-2.0.1+mars3.10.2.6torch2.13`（仅作目标形态参照/oracle，非直接使用物） |
| `~/fa-venv` | hpcc torch / triton / flash_attn 供应 venv | 构建期与运行期均经 PYTHONPATH 复用其 site-packages |

## 构建环境变量（完整集合）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir            # cu-bridge 包装目录（nvcc/gnu → cucc → htcc）
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$HOME/fa-venv/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200  # htcc 长编译防超时
export MAX_JOBS=8                           # 限核编译（taskset -c 0-7 配套）
export PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages
```

## 运行环境变量

```bash
export HPCC_PATH=/opt/hpcc                  # 必须先于 import torch
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages
export CUDA_VISIBLE_DEVICES=<卡号>          # 套件内部固定使用掩码后的 cuda:0
# 可选验证钩子：
# SAGE_ATTN_FORCE_FP8=1   越过 FP8 路径设备门控（非 htcore1600 卡上实测 emulated FP8 内核）
```

## 依赖安装来源（离线）

- 全部依赖离线 wheel 本地安装：`pip install --no-index --find-links <wheelhouse> --no-deps <pkg>`
- 本仓新增依赖（torch/triton 之外的运行依赖）见 `mars/requirements.txt`；
  安装脚本 `mars/scripts/install_deps.sh`（离线感知）。

## GPU 排队纪律（共享机）

- 测试前 `ht-smi | tail -12` 确认目标卡空闲（Process 段无进程）；
- 排队锁：`flock -w 7200 /home/test/.gpu-test.lock <cmd>`（勿加 `--`）；
- 测毕复核释放（Process 段 `no process found`）；GPU0 为外部服务卡，勿动。
