# Adapted from deepseek-ai/FlashMLA(https://github.com/deepseek-ai/FlashMLA)
from typing import Any, List, Literal, Optional, Tuple, Union

import torch
from sageattention.triton.core import (
    has_htcore1600_fp8_pv_binding,
    sageattn_qk_int8_pv_fp16,
    sageattn_qk_int8_pv_fp8,
)


def _is_htcore1600(device: torch.device) -> bool:
    """PyTorch maps Mars htcore1600 (W600-U) to CUDA capability sm87/sm89."""
    return torch.cuda.get_device_capability(device) == (8, 9) or torch.cuda.get_device_capability(device) == (8, 7)


def sageattn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
    return_lse: bool = False,
    **kwargs: Any,
):
    """
    Automatically selects the appropriate implementation of the SageAttention kernel based on the GPU compute capability.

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

    is_causal : bool
        Whether to apply causal mask to the attention matrix. Only applicable when qo_len == kv_len.
        Default: False.

    sm_scale : Optional[float]
        The scale used in softmax, if not provided, will be set to ``1.0 / sqrt(head_dim)``.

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
    - The tensors `q`, `k`, and `v` must have the dtype ``torch.float16`` or ``torch.bfloat16``
    - All tensors must be on the same cuda device.
    """

    if tensor_layout not in ("HND", "NHD"):
        raise ValueError("tensor_layout must be 'HND' or 'NHD'")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Q, K and V must be rank-4 tensors")

    # The htcore kernels use NHD internally.  Preserve the upstream public
    # default (HND) by canonicalizing at the Python API boundary.
    restore_hnd = tensor_layout == "HND"
    if restore_hnd:
        q_nhd = q.transpose(1, 2).contiguous()
        k_nhd = k.transpose(1, 2).contiguous()
        v_nhd = v.transpose(1, 2).contiguous()
    else:
        q_nhd, k_nhd, v_nhd = q.contiguous(), k.contiguous(), v.contiguous()

    if (q_nhd.shape[-1] != 128 or k_nhd.shape[-1] != 128 or
            v_nhd.shape[-1] != 128):
        raise ValueError("htcore SageAttention requires head_dim=128")
    if (q_nhd.shape[0] != k_nhd.shape[0] or k_nhd.shape != v_nhd.shape or
            q_nhd.shape[1] <= 0 or k_nhd.shape[1] <= 0):
        raise ValueError("invalid NHD Q/K/V batch, sequence or K/V shapes")
    if q_nhd.shape[2] < k_nhd.shape[2] or q_nhd.shape[2] % k_nhd.shape[2]:
        raise ValueError("num_qo_heads must be divisible by num_kv_heads")
    if (q_nhd.dtype not in (torch.float16, torch.bfloat16) or
            q_nhd.dtype != k_nhd.dtype or q_nhd.dtype != v_nhd.dtype):
        raise ValueError("Q, K and V must share FP16 or BF16 dtype")
    if q_nhd.device != k_nhd.device or q_nhd.device != v_nhd.device:
        raise ValueError("Q, K and V must be on the same device")

    # Only htcore1600 has the FP8-PV implementation.  Keep INT8-QK + FP16-PV
    # as the established fallback on htcore1000/htcore1500 and unsupported
    # htcore1600 cases.  The htcore1600 C++ API tiles arbitrary Sq internally.
    if (has_htcore1600_fp8_pv_binding() and _is_htcore1600(q_nhd.device) and
            (not is_causal or k_nhd.shape[1] >= q_nhd.shape[1])):
        out, lse = sageattn_qk_int8_pv_fp8(
            q_nhd, k_nhd, v_nhd, tensor_layout="NHD", is_causal=is_causal,
            sm_scale=sm_scale, smooth_k=smooth_k, return_lse=True, **kwargs)
    else:
        out, lse = sageattn_qk_int8_pv_fp16(
            q_nhd, k_nhd, v_nhd, tensor_layout="NHD", is_causal=is_causal,
            sm_scale=sm_scale, smooth_k=smooth_k, return_lse=True, **kwargs)

    if restore_hnd:
        out = out.transpose(1, 2).contiguous()
    return (out, lse) if return_lse else out

def sageattn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
    **kwargs: Any,
) -> torch.Tensor:
    """

    Parameters
    ----------
    q : torch.Tensor
        The query tensor, shape: ``[cu_seqlens_q[-1], num_qo_heads, head_dim]``.

    k : torch.Tensor
        The key tensor, shape: ``[cu_seqlens_k[-1], num_kv_heads, head_dim]``.

    v : torch.Tensor
        The value tensor, shape: ``[cu_seqlens_k[-1], num_kv_heads, head_dim]``.

    cu_seqlens_q : torch.Tensor
        The cumulative sequence lengths for the query sequences in the batch, used to index into `q`.
        Shape: ``[batch_size + 1]``, where each entry represents the cumulative length of sequences up to that batch index.

    cu_seqlens_k : torch.Tensor
        The cumulative sequence lengths for the key and value sequences in the batch, used to index into `k` and `v`.
        Shape: ``[batch_size + 1]``, where each entry represents the cumulative length of sequences up to that batch index.

    max_seqlen_q : int
        The maximum sequence length for the query tensor in the batch.

    max_seqlen_k : int
        The maximum sequence length for the key and value tensors in the batch.

    is_causal : bool
        Whether to apply causal mask to the attention matrix. Only applicable when qo_len == kv_len for each sequence.
        Default: False.

    sm_scale : Optional[float]
        The scale used in softmax, if not provided, will be set to ``1.0 / sqrt(head_dim)``.

    smooth_k : bool
        Whether to smooth the key tensor by subtracting the mean along the sequence dimension.
        Default: True.

    Returns
    -------
    torch.Tensor
        The output tensor, shape: ``[cu_seqlens_q[-1], num_qo_heads, head_dim]``.

    Note
    ----
    - ``num_qo_heads`` must be divisible by ``num_kv_heads``.
    - The tensors `q`, `k`, and `v` must have the dtype ``torch.float16``, ``torch.bfloat16`` or ``torch.float32``.
    - The tensors `cu_seqlens_q` and `cu_seqlens_k` must have the dtype ``torch.int32`` or ``torch.int64``.
    - All tensors must be on the same cuda device.
    - `smooth_k` will introduce slight overhead but will improve the accuracy under most circumstances.
    """
    raise NotImplementedError(
        "sageattn_varlen is not implemented for htcore1600 INT8-QK/FP8-PV"
    )
