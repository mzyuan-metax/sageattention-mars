/******************************************************************************
 * Copyright (c) 2024 by SageAttention team.
 * Licensed under the Apache License, Version 2.0 (the "License").
 *
 * SageAttention-Mars: quantized attention forward entry points (sage_attn_cuda).
 ******************************************************************************/

#pragma once

#include <torch/extension.h>
#include <tuple>

namespace sage_attn {

// Forward params for the quantized attention kernel. All Q/K/V/O tensors are NHD
// ([batch, seqlen, heads, head_dim], head_dim=128, contiguous). Q/K arrive already
// quantized (int8 or e4m3) with per-block fp32 scales; the sm_scale is baked into Q
// by the Python-side quantizer, so the kernel applies only the block scales.
struct SageFwdParams {
    const void* q_ptr;        // [B, Sq, Hq, D]   int8 / e4m3
    const void* k_ptr;        // [B, Sk, Hkv, D]  int8 / e4m3
    const void* v_ptr;        // [B, Sk, Hkv, D]  fp16 / e4m3 / bf16
    void* o_ptr;              // [B, Sq, Hq, D]   output element
    float* lse_ptr;           // [B, Hq, Sq]      natural-log LSE
    const float* q_scale_ptr; // [B, Hq, ceil(Sq/BLKQ)]
    const float* k_scale_ptr; // [B, Hkv, ceil(Sk/BLKK)]
    const float* v_scale_ptr; // [B, Hkv] or nullptr (per-head V scale, fused-PV paths)

    int batch;
    int seqlen_q;
    int seqlen_k;
    int h_q;
    int h_kv;
    int head_dim;
    int q_scale_blocks;  // ceil(Sq / BLKQ) — number of Q scale entries per (b, h)
    int k_scale_blocks;  // ceil(Sk / BLKK) — number of K scale entries per (b, h)

    int64_t q_batch_stride, q_row_stride, q_head_stride;
    int64_t k_batch_stride, k_row_stride, k_head_stride;
    int64_t v_batch_stride, v_row_stride, v_head_stride;
    int64_t o_batch_stride, o_row_stride, o_head_stride;
    int64_t lse_batch_stride, lse_head_stride;
};

// Binding 1: INT8-QK (per-64-row quantized, consumed per-128-row groups — see
// README "Known limitations") + FP16-PV, FP32 accumulation. V must be FP16.
// Returns (out fp16, lse fp32 natural-log).
std::tuple<torch::Tensor, torch::Tensor> qk_int8_sv_f16_accum_f32_attn(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor query_scale, torch::Tensor key_scale, bool is_causal);

// Binding 2 (htcore1600 series): INT8-QK + FP8(e4m3)-PV with one FP32 scale per KV
// head applied after the PV contraction. Returns (out fp16, lse fp32).
std::tuple<torch::Tensor, torch::Tensor> qk_int8_p_fp8_v_fp8_scaled_attn(
    const torch::Tensor& query, const torch::Tensor& key, const torch::Tensor& value,
    const torch::Tensor& query_scale, const torch::Tensor& key_scale,
    const torch::Tensor& v_scale, bool is_causal);

// Binding 3 (htcore1600 series): FP8(e4m3)-QK + BF16-PV, FP32 accumulation.
// Returns (out bf16, lse fp32).
std::tuple<torch::Tensor, torch::Tensor> qk_fp8_sv_bf16_accum_f32_attn(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor query_scale, torch::Tensor key_scale, bool is_causal);

// Whether this extension ships the FP8-PV (htcore1600) kernels.
bool is_htcore1600_built();

// ---------------------------------------------------------------------------
// Kernel launch entry points (defined in the csrc/inst instantiation TUs;
// host-only translation units call these instead of the device templates).
// ---------------------------------------------------------------------------
void run_sage_fwd_int8_fp16(const SageFwdParams& params, cudaStream_t stream, bool is_causal);
void run_sage_fwd_int8_fp8v(const SageFwdParams& params, cudaStream_t stream, bool is_causal);
void run_sage_fwd_fp8_bf16(const SageFwdParams& params, cudaStream_t stream, bool is_causal);

} // namespace sage_attn