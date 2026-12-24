# SageAttention-Mars build script.
#
# HPCC/Mars port: under HPCC_PATH the build goes through cu-bridge
# (nvcc -> cucc -> htcc, targeting htcore1000/1500). htcc rejects the NVIDIA-only
# nvcc options (-gencode / --expt-relaxed-constexpr / --expt-extended-lambda /
# --use_fast_math / --threads), so they are dropped; the SDK's hctlass/cute
# (/opt/hpcc/include) provides the MMA atoms — no bundled CUTLASS is needed.

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension,
)

this_dir = Path(__file__).parent.resolve()

name = "sageattention"


def get_package_version():
    with open(this_dir / "sageattention" / "__init__.py", "r") as f:
        version_match = re.search(r"^__version__\s*=\s*(.*)$", f.read(), re.MULTILINE)
    public_version = ast.literal_eval(version_match.group(1))
    local_version = os.environ.get("SAGEATTN_LOCAL_VERSION")
    if local_version:
        return f"{public_version}+{local_version}"
    # Default mars version identifier: <framework><framework version>-hpcc<SDK
    # version> (PEP 440 local segment keeps the "+" separator by technical
    # exception).  The SDK version is pinned here because the target stack is
    # fixed per branch; override with SAGEATTN_LOCAL_VERSION when needed.
    return f"{public_version}+sageattention{public_version}-hpcc3.10.2.6"


ext_modules = []

HPCC_BUILD = bool(os.environ.get("HPCC_PATH"))

nvcc_flags = [
    "-O3",
    "-std=c++17",
    "-w",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
]
cxx_flags = ["-O3", "-std=c++17", "-w"]

if not HPCC_BUILD:
    # Non-HPCC (reference NVIDIA) builds are not part of this port; keep the
    # option list empty rather than guessing gencode flags.
    pass

ext_modules.append(
    CUDAExtension(
        name="sage_attn_cuda",
        sources=[
            "csrc/sage_attn_binding.cpp",
            "csrc/inst/sage_fwd_int8_fp16.cu",
            "csrc/inst/sage_fwd_int8_fp8v.cu",
            "csrc/inst/sage_fwd_fp8_bf16.cu",
        ],
        extra_compile_args={
            "cxx": cxx_flags,
            "nvcc": nvcc_flags,
        },
        include_dirs=[
            this_dir / "csrc",
        ],
    )
)

setup(
    name=name,
    version=get_package_version(),
    packages=["sageattention", "sageattention.triton"],
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
    install_requires=["torch", "einops", "packaging", "ninja"],
    python_requires=">=3.10",
    author="SageAttention team (Mars HTHPCC port)",
    description="SageAttention quantized attention kernels for Mars HTHPCC (hpcc)",
    license="Apache-2.0",
)