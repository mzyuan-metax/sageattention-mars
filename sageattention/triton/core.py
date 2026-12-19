
import torch
import sage_attn_cuda
from typing import Any, List, Literal, Optional, Tuple, Union

from .quant_per_block import per_block_int8 as per_block_int8_triton
from sageattention.fp8 import _quantize_per_head as per_head_fp8_triton


def has_htcore1600_fp8_pv_binding() -> bool:
    """Whether this extension was compiled with ``-DHTCORE1600``."""
    return (
        hasattr(sage_attn_cuda, "is_htcore1600_built")
        and sage_attn_cuda.is_htcore1600_built()
        and hasattr(sage_attn_cuda, "qk_int8_p_fp8_v_fp8_scaled_attn")
    )


@torch.compiler.disable
def sageattn_qk_int8_pv_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "NHD",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
    return_lse: bool = False,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None]:
    """htcore1600 tiled INT8-QK + FP8-PV SageAttention path.

    Q/K use per-block INT8 quantizer.  V uses one scale per KV head,
    which is applied during final softmax normalization after PV MMA directly accumulates into ``acc_o``.
    """
    if not has_htcore1600_fp8_pv_binding():
        raise RuntimeError(
            "INT8-QK + FP8-PV requires a SageAttention extension built with "
            "FLASHATTN_BUILD_PROJECTS including htcore1600"
        )
    if (tensor_layout != "NHD" or q.ndim != 4 or
            q.dtype not in (torch.float16, torch.bfloat16) or q.shape[1] <= 0 or
            q.dtype != k.dtype or q.dtype != v.dtype or
            q.shape[-1] != 128 or k.shape != v.shape or q.shape[0] != k.shape[0] or
            q.shape[2] < k.shape[2] or q.shape[2] % k.shape[2] or
            (is_causal and k.shape[1] < q.shape[1])):
        raise ValueError("INT8 QK + FP8 PV path requires NHD BF16/FP16, Sq>0, D=128, Hq divisible by Hkv; causal requires Sk >= Sq")
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    torch.cuda.set_device(v.device)
    km = k.mean(dim=1, keepdim=True) if smooth_k else None
    q_int8, q_scale, k_int8, k_scale = per_block_int8_triton(
        q, k, km=km, BLKQ=128, BLKK=64, sm_scale=sm_scale, tensor_layout="NHD")
    v_fp8, v_scale = per_head_fp8_triton(v, multiplier=1.0)
    out, lse = sage_attn_cuda.qk_int8_p_fp8_v_fp8_scaled_attn(
        q_int8.contiguous(), k_int8.contiguous(), v_fp8.contiguous(),
        q_scale.contiguous(), k_scale.contiguous(), v_scale.contiguous(), is_causal)
    if km is not None:
        q_per_kv_head = q.shape[2] // k.shape[2]
        km_for_lse = km.repeat_interleave(q_per_kv_head, dim=2)
        lse = lse + ((q.float() * km_for_lse.float()).sum(dim=-1) * sm_scale).permute(0, 2, 1)
    return out.to(q.dtype), lse

@torch.compiler.disable
def sageattn_qk_int8_pv_fp16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "NHD",
    quantization_backend: str = "triton",
    is_causal: bool =False,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
    return_lse: bool = False,
    **kwargs: Any,
) -> torch.Tensor:
    """
    SageAttention with per-block INT8 quantization for Q and K, FP16 PV with FP16 accumulation, implemented using Triton.
    The FP16 accumulator is added to a FP32 buffer immediately after each iteration.

    Parameters
    ----------
    q : torch.Tensor
        The query tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    k : torch.Tensor
        The key tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    v : torch.Tensor
        The value tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    tensor_layout : str
        The tensor layout, either "HND" or "NHD".
        Default: "HND".

    quantization_backend : str
        The quantization backend, either "triton" or "cuda".
        "cuda" backend offers better performance due to kernel fusion.

    is_causal : bool
        Whether to apply causal mask to the attention matrix. Only applicable when qo_len == kv_len.
        Default: False.

    sm_scale : Optional[float]
        The scale used in softmax, if not provided, will be set to ``1.0 / sqrt(head_dim)``.

    smooth_k : bool
        Whether to smooth the key tensor by subtracting the mean along the sequence dimension.
        Default: True.

    return_lse : bool
        Whether to return the log sum of the exponentiated attention weights. Used for cases like Ring Attention.
        Default: False.

    Returns
    -------
    torch.Tensor
        The output tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    torch.Tensor
        The logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax normalization factor).
        Shape: ``[batch_size, num_qo_heads, qo_len]``.
        Only returned if `return_lse` is True.

    Note
    ----
    - ``num_qo_heads`` must be divisible by ``num_kv_heads``.
    - The tensors `q`, `k`, and `v` must have the dtype ``torch.float16``, ``torch.bfloat16`` or ``torch.float32``.
    - All tensors must be on the same cuda device.
    - `smooth_k` will introduce slight overhead but will improve the accuracy under most circumstances.
    """

    dtype = q.dtype
    assert q.is_cuda, "Input tensors must be on cuda."
    assert dtype in [torch.float16, torch.bfloat16], "Input tensors must be in dtype of torch.float16 or torch.bfloat16"
    assert q.device == k.device == v.device, "All tensors must be on the same device."
    assert q.dtype == k.dtype == v.dtype, "All tensors must have the same dtype."

    # only support NHD
    assert tensor_layout == "NHD"

    # FIXME(DefTruth): make sage attention work compatible with distributed
    # env, for example, xDiT which launch by torchrun. Without this workaround,
    # sage attention will run into illegal memory access error after first
    # inference step in distributed env for multi gpus inference. This small
    # workaround also make sage attention work compatible with torch.compile
    # through non-fullgraph compile mode.
    torch.cuda.set_device(v.device)

    head_dim_og = q.size(-1)

    if head_dim_og < 64:
        q = torch.nn.functional.pad(q, (0, 64 - head_dim_og))
        k = torch.nn.functional.pad(k, (0, 64 - head_dim_og))
        v = torch.nn.functional.pad(v, (0, 64 - head_dim_og))
    elif head_dim_og > 64 and head_dim_og < 128:
        q = torch.nn.functional.pad(q, (0, 128 - head_dim_og))
        k = torch.nn.functional.pad(k, (0, 128 - head_dim_og))
        v = torch.nn.functional.pad(v, (0, 128 - head_dim_og))
    elif head_dim_og > 128:
        raise ValueError(f"Unsupported head_dim: {head_dim_og}")

    # assert last dim is contiguous
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1, "Last dim of qkv must be contiguous."

    seq_dim = 1 if tensor_layout == "NHD" else 2

    if smooth_k:
        km = k.mean(dim=seq_dim, keepdim=True)
        if return_lse:
            if tensor_layout == "NHD":
                q_per_kv_head = q.shape[2] // k.shape[2]
                km_for_lse = km.repeat_interleave(q_per_kv_head, dim=2)
                lse_correction = torch.matmul(
                    q.transpose(1, 2), km_for_lse.transpose(1, 2).transpose(2, 3)
                ).squeeze(-1).to(torch.float32)
            else:
                lse_correction = torch.matmul(q, km.transpose(2, 3)).squeeze(-1).to(torch.float32)
    else:
        km = None

    if dtype == torch.bfloat16 or dtype == torch.float32:
        v = v.to(torch.float16)

    if sm_scale is None:
        sm_scale = 1.0 / (head_dim_og ** 0.5)

    # now only support per block.
    # BLKQ must match the kernel's Q-scale consumption granularity (one scale
    # per 128-row group; upstream v2.0.1 default).  The vendor reference's fp16
    # path deviated from this (BLKQ=64 production vs 128-row-group consumption,
    # a producer/consumer mismatch for Sq>64); this port keeps producer and
    # consumer self-consistent — see AGENTS.md §5.1 / §7 "已修复".
    q_int8, q_scale, k_int8, k_scale = per_block_int8_triton(q, k, km=km, BLKQ=128, BLKK=64, sm_scale=sm_scale, tensor_layout=tensor_layout)

    out, lse = sage_attn_cuda.qk_int8_sv_f16_accum_f32_attn(q_int8, k_int8, v, q_scale, k_scale, is_causal)

    # if is_causal:
    #     o, lse = attn_true(q_int8, k_int8, v, q_scale, k_scale, tensor_layout=tensor_layout, output_dtype=dtype, return_lse=return_lse)
    # else:
    #     o, lse = attn_false(q_int8, k_int8, v, q_scale, k_scale, tensor_layout=tensor_layout, output_dtype=dtype, return_lse=return_lse)

    # o = o[..., :head_dim_og]

    # if return_lse:
    #     return o, lse / 1.44269504 + lse_correction * sm_scale if smooth_k else lse / 1.44269504
    # else:
    #     return o
    return out, lse
