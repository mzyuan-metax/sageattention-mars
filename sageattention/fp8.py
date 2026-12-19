import math
from typing import Optional

import torch
import triton
import triton.language as tl

import sage_attn_cuda


@triton.jit
def _quantize_e4m3_per_block(x, y, scale, seqlen: tl.constexpr,
                              stride_b, stride_h, stride_n,
                              scale_stride_b, scale_stride_h,
                              multiplier: tl.constexpr, block: tl.constexpr,
                              head_dim: tl.constexpr):
    block_id = tl.program_id(0)
    head_id = tl.program_id(1)
    batch_id = tl.program_id(2)
    offsets_n = block_id * block + tl.arange(0, block)
    offsets_d = tl.arange(0, head_dim)
    ptr = x + batch_id * stride_b + head_id * stride_h + offsets_n[:, None] * stride_n + offsets_d[None, :]
    mask = offsets_n[:, None] < seqlen
    values = tl.load(ptr, mask=mask, other=0.0).to(tl.float32) * multiplier
    amax = tl.max(tl.abs(values))
    # E4M3FN's largest finite magnitude.  Keep this literal in the JIT body
    # so Triton treats it as a compile-time constant.
    block_scale = tl.maximum(amax / 448.0, 1.0e-8)
    out = y + batch_id * stride_b + head_id * stride_h + offsets_n[:, None] * stride_n + offsets_d[None, :]
    tl.store(out, (values / block_scale).to(tl.float8e4nv), mask=mask)
    tl.store(scale + batch_id * scale_stride_b + head_id * scale_stride_h + block_id, block_scale)


def _quantize(x: torch.Tensor, *, block: int, multiplier: float):
    assert x.ndim == 4 and x.shape[-1] == 128 and x.stride(-1) == 1
    b, seqlen, heads, d = x.shape
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((b, heads, triton.cdiv(seqlen, block)), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(seqlen, block), heads, b)
    _quantize_e4m3_per_block[grid](
        x, y, scales, seqlen,
        x.stride(0), x.stride(2), x.stride(1),
        scales.stride(0), scales.stride(1),
        multiplier=multiplier, block=block, head_dim=d,
    )
    return y, scales


@triton.jit
def _amax_e4m3_per_head_partial(x, partial_amax, seqlen: tl.constexpr,
                                 stride_b, stride_h, stride_n,
                                 partial_stride_b, partial_stride_h,
                                 multiplier: tl.constexpr, block: tl.constexpr,
                                 head_dim: tl.constexpr):
    block_id = tl.program_id(0)
    head_id = tl.program_id(1)
    batch_id = tl.program_id(2)
    offsets_n = block_id * block + tl.arange(0, block)
    offsets_d = tl.arange(0, head_dim)
    ptr = x + batch_id * stride_b + head_id * stride_h + offsets_n[:, None] * stride_n + offsets_d[None, :]
    values = tl.load(ptr, mask=offsets_n[:, None] < seqlen, other=0.0).to(tl.float32) * multiplier
    tl.store(partial_amax + batch_id * partial_stride_b + head_id * partial_stride_h + block_id,
             tl.max(tl.abs(values)))


@triton.jit
def _reduce_e4m3_per_head_scale(partial_amax, scale, num_blocks: tl.constexpr,
                                 partial_stride_b, partial_stride_h,
                                 scale_stride_b, scale_stride_h,
                                 reduction_block: tl.constexpr):
    head_id = tl.program_id(0)
    batch_id = tl.program_id(1)
    offsets = tl.arange(0, reduction_block)
    amax = tl.max(tl.load(partial_amax + batch_id * partial_stride_b + head_id * partial_stride_h + offsets,
                          mask=offsets < num_blocks, other=0.0))
    tl.store(scale + batch_id * scale_stride_b + head_id * scale_stride_h,
             tl.maximum(amax / 448.0, 1.0e-8))


@triton.jit
def _quantize_e4m3_per_head(x, y, scale, seqlen: tl.constexpr,
                             stride_b, stride_h, stride_n,
                             scale_stride_b, scale_stride_h,
                             multiplier: tl.constexpr, block: tl.constexpr,
                             head_dim: tl.constexpr):
    block_id = tl.program_id(0)
    head_id = tl.program_id(1)
    batch_id = tl.program_id(2)
    offsets_n = block_id * block + tl.arange(0, block)
    offsets_d = tl.arange(0, head_dim)
    ptr = x + batch_id * stride_b + head_id * stride_h + offsets_n[:, None] * stride_n + offsets_d[None, :]
    values = tl.load(ptr, mask=offsets_n[:, None] < seqlen, other=0.0).to(tl.float32) * multiplier
    head_scale = tl.load(scale + batch_id * scale_stride_b + head_id * scale_stride_h)
    out = y + batch_id * stride_b + head_id * stride_h + offsets_n[:, None] * stride_n + offsets_d[None, :]
    tl.store(out, (values / head_scale).to(tl.float8e4nv), mask=offsets_n[:, None] < seqlen)


def _quantize_per_head(x: torch.Tensor, *, multiplier: float, block: int = 64):
    """FA3-style FP8 quantization with one scale per NHD KV head."""
    assert x.ndim == 4 and x.shape[-1] == 128 and x.stride(-1) == 1
    b, seqlen, heads, d = x.shape
    num_blocks = triton.cdiv(seqlen, block)
    partial_amax = torch.empty((b, heads, num_blocks), device=x.device, dtype=torch.float32)
    scales = torch.empty((b, heads), device=x.device, dtype=torch.float32)
    grid = (num_blocks, heads, b)
    _amax_e4m3_per_head_partial[grid](
        x, partial_amax, seqlen,
        x.stride(0), x.stride(2), x.stride(1),
        partial_amax.stride(0), partial_amax.stride(1),
        multiplier=multiplier, block=block, head_dim=d,
    )
    _reduce_e4m3_per_head_scale[(heads, b)](
        partial_amax, scales, num_blocks,
        partial_amax.stride(0), partial_amax.stride(1),
        scales.stride(0), scales.stride(1),
        reduction_block=triton.next_power_of_2(num_blocks),
    )
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    _quantize_e4m3_per_head[grid](
        x, y, scales, seqlen,
        x.stride(0), x.stride(2), x.stride(1),
        scales.stride(0), scales.stride(1),
        multiplier=multiplier, block=block, head_dim=d,
    )
    return y, scales


def sageattn_fp8(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
                  is_causal: bool = False, sm_scale: Optional[float] = None,
                  smooth_k: bool = False):
    """FP8 SageAttention on htcore1600 for NHD BF16 inputs and head_dim=128."""
    if not hasattr(sage_attn_cuda, "qk_fp8_sv_bf16_accum_f32_attn"):
        raise RuntimeError(
            "FP8 SageAttention requires a SageAttention extension built with "
            "FLASHATTN_BUILD_PROJECTS including htcore1600"
        )
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("FP8 SageAttention currently requires BF16 Q/K/V")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or q.shape[-1] != 128:
        raise ValueError("expected NHD Q/K/V tensors with head_dim=128")
    if q.shape[0] != k.shape[0] or k.shape != v.shape or q.shape[2] % k.shape[2]:
        raise ValueError("invalid batch, KV or GQA dimensions")
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    lse_correction = None
    if smooth_k:
        k_mean = k.mean(dim=1, keepdim=True)
        k = k - k_mean
        # Centering K shifts every logit in a Q row by the same value.  It
        # leaves softmax(O) unchanged, but the returned natural-log LSE must
        # be restored to the coordinate system of the original K.
        lse_correction = (q.float() * k_mean.float()).sum(dim=-1) * sm_scale
    q_fp8, q_scale = _quantize(q, block=128, multiplier=sm_scale)
    k_fp8, k_scale = _quantize(k, block=64, multiplier=1.0)
    out, lse = sage_attn_cuda.qk_fp8_sv_bf16_accum_f32_attn(
        q_fp8, k_fp8, v, q_scale, k_scale, is_causal
    )
    if lse_correction is not None:
        lse = lse + lse_correction.permute(0, 2, 1)
    return out, lse
