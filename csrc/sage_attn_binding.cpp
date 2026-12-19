/******************************************************************************
 * Copyright (c) 2024 by SageAttention team.
 * Licensed under the Apache License, Version 2.0 (the "License").
 *
 * SageAttention-Mars: host-side entry points + pybind for the sage_attn_cuda
 * extension. Quantization happens Python-side (Triton per-block int8 / e4m3
 * quantizers); the kernels here consume pre-quantized Q/K (and optionally V)
 * with their block scales.
 ******************************************************************************/

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>

#include "sage_attn_cuda.h"

namespace sage_attn {

// ---------------------------------------------------------------------------
// Device gating for the FP8-PV paths.
//
// The FP8 kernels ship in every build (the SDK provides an exact FP8->FP16
// dequantization path, so the FP8 contractions run on any htcore generation).
// To stay observationally identical to the reference extension, the bindings
// reproduce its runtime gate: the FP8-PV entry points only execute on the
// htcore1600 device series (compute capability 8.7 / 8.9) and raise otherwise.
// SAGE_ATTN_FORCE_FP8=1 lifts the gate (verification hook for non-1600 cards).
// ---------------------------------------------------------------------------
static bool htcore1600_device_allowed() {
    if (const char* force = std::getenv("SAGE_ATTN_FORCE_FP8"); force != nullptr && force[0] == '1') {
        return true;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp props;
    if (cudaGetDeviceProperties(&props, dev) != cudaSuccess) {
        return false;
    }
    return (props.major == 8 && (props.minor == 7 || props.minor == 9));
}

#define SAGE_CHECK_CUDA(cond, msg) do if (!(cond)) { throw std::runtime_error(msg); } while (0)

static void check_qkv_common(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v) {
    SAGE_CHECK_CUDA(q.is_cuda() && k.is_cuda() && v.is_cuda(), "Q/K/V must be CUDA tensors");
    SAGE_CHECK_CUDA(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "Q/K/V must be rank-4 NHD tensors");
    SAGE_CHECK_CUDA(q.size(3) == 128 && k.size(3) == 128 && v.size(3) == 128,
                    "SageAttention-Mars requires head_dim=128");
    SAGE_CHECK_CUDA(q.size(0) == k.size(0) && k.size(0) == v.size(0), "Q/K/V batch mismatch");
    SAGE_CHECK_CUDA(k.size(1) == v.size(1), "K/V seqlen mismatch");
    SAGE_CHECK_CUDA(q.size(2) >= k.size(2) && q.size(2) % k.size(2) == 0,
                    "num_qo_heads must be divisible by num_kv_heads");
    SAGE_CHECK_CUDA(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                    "Q/K/V must be contiguous (NHD)");
}

static void check_scales(const torch::Tensor& q_scale, const torch::Tensor& k_scale,
                         int batch, int h_q, int h_kv, int seqlen_q, int seqlen_k) {
    SAGE_CHECK_CUDA(q_scale.scalar_type() == at::kFloat && k_scale.scalar_type() == at::kFloat,
                    "Q/K scales must be fp32");
    const int q_blocks = (seqlen_q + 63) / 64;
    const int k_blocks = (seqlen_k + 63) / 64;
    SAGE_CHECK_CUDA(q_scale.dim() == 3 && q_scale.size(0) == batch && q_scale.size(1) == h_q
                    && q_scale.size(2) >= (q_blocks + 1) / 2 && q_scale.is_contiguous(),
                    "unexpected Q scale shape");
    SAGE_CHECK_CUDA(k_scale.dim() == 3 && k_scale.size(0) == batch && k_scale.size(1) == h_kv
                    && k_scale.size(2) >= k_blocks && k_scale.is_contiguous(),
                    "unexpected K scale shape");
}

static SageFwdParams make_params(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                                 const torch::Tensor& q_scale, const torch::Tensor& k_scale,
                                 const torch::Tensor* v_scale, torch::Tensor& o, torch::Tensor& lse) {
    SageFwdParams p{};
    const int batch = q.size(0), seqlen_q = q.size(1), h_q = q.size(2);
    const int seqlen_k = k.size(1), h_kv = k.size(2);
    p.q_ptr = q.data_ptr();
    p.k_ptr = k.data_ptr();
    p.v_ptr = v.data_ptr();
    p.o_ptr = o.data_ptr();
    p.lse_ptr = reinterpret_cast<float*>(lse.data_ptr());
    p.q_scale_ptr = reinterpret_cast<const float*>(q_scale.data_ptr());
    p.k_scale_ptr = reinterpret_cast<const float*>(k_scale.data_ptr());
    p.v_scale_ptr = v_scale ? reinterpret_cast<const float*>(v_scale->data_ptr()) : nullptr;
    p.batch = batch;
    p.seqlen_q = seqlen_q;
    p.seqlen_k = seqlen_k;
    p.h_q = h_q;
    p.h_kv = h_kv;
    p.head_dim = 128;
    p.q_scale_blocks = q_scale.size(2);
    p.k_scale_blocks = k_scale.size(2);
    p.q_batch_stride = q.stride(0); p.q_row_stride = q.stride(1); p.q_head_stride = q.stride(2);
    p.k_batch_stride = k.stride(0); p.k_row_stride = k.stride(1); p.k_head_stride = k.stride(2);
    p.v_batch_stride = v.stride(0); p.v_row_stride = v.stride(1); p.v_head_stride = v.stride(2);
    p.o_batch_stride = o.stride(0); p.o_row_stride = o.stride(1); p.o_head_stride = o.stride(2);
    p.lse_batch_stride = lse.stride(0); p.lse_head_stride = lse.stride(1);
    return p;
}

// ---------------------------------------------------------------------------
// Binding 1: INT8-QK + FP16-PV (fp32 accumulation). Output dtype: fp16.
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> qk_int8_sv_f16_accum_f32_attn(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor query_scale, torch::Tensor key_scale, bool is_causal) {

    check_qkv_common(query, key, value);
    SAGE_CHECK_CUDA(query.scalar_type() == at::kChar && key.scalar_type() == at::kChar,
                    "Q/K must be int8 (pre-quantized)");
    SAGE_CHECK_CUDA(value.scalar_type() == at::kHalf,
                    "V must be fp16 for the INT8-QK + FP16-PV path");
    check_scales(query_scale, key_scale, query.size(0), query.size(2), key.size(2),
                 query.size(1), key.size(1));

    auto out = torch::empty({query.size(0), query.size(1), query.size(2), 128},
                            query.options().dtype(at::kHalf));
    auto lse = torch::empty({query.size(0), query.size(2), query.size(1)},
                            query.options().dtype(at::kFloat));
    SageFwdParams params = make_params(query, key, value, query_scale, key_scale, nullptr, out, lse);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    run_sage_fwd_int8_fp16(params, stream, is_causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse};
}

// ---------------------------------------------------------------------------
// Binding 2 (htcore1600 series): INT8-QK + FP8(e4m3)-PV, per-KV-head V scale.
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> qk_int8_p_fp8_v_fp8_scaled_attn(
    const torch::Tensor& query, const torch::Tensor& key, const torch::Tensor& value,
    const torch::Tensor& query_scale, const torch::Tensor& key_scale,
    const torch::Tensor& v_scale, bool is_causal) {

    if (!htcore1600_device_allowed()) {
        throw std::runtime_error("INT8 QK + FP8 PV scaled attention requires htcore1600");
    }
    check_qkv_common(query, key, value);
    SAGE_CHECK_CUDA(query.scalar_type() == at::kChar && key.scalar_type() == at::kChar,
                    "Q/K must be int8 (pre-quantized)");
    SAGE_CHECK_CUDA(value.scalar_type() == at::kFloat8_e4m3fn,
                    "V must be float8_e4m3fn (pre-quantized)");
    check_scales(query_scale, key_scale, query.size(0), query.size(2), key.size(2),
                 query.size(1), key.size(1));
    SAGE_CHECK_CUDA(v_scale.scalar_type() == at::kFloat && v_scale.dim() == 2
                    && v_scale.size(0) == query.size(0) && v_scale.size(1) == key.size(2)
                    && v_scale.is_contiguous(),
                    "V scale must be fp32 [batch, num_kv_heads]");

    auto out = torch::empty({query.size(0), query.size(1), query.size(2), 128},
                            query.options().dtype(at::kHalf));
    auto lse = torch::empty({query.size(0), query.size(2), query.size(1)},
                            query.options().dtype(at::kFloat));
    SageFwdParams params = make_params(query, key, value, query_scale, key_scale, &v_scale, out, lse);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    run_sage_fwd_int8_fp8v(params, stream, is_causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse};
}

// ---------------------------------------------------------------------------
// Binding 3 (htcore1600 series): FP8(e4m3)-QK + BF16-PV (fp32 accumulation).
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> qk_fp8_sv_bf16_accum_f32_attn(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor query_scale, torch::Tensor key_scale, bool is_causal) {

    if (!htcore1600_device_allowed()) {
        throw std::runtime_error("FP8 SageAttention requires htcore1600");
    }
    check_qkv_common(query, key, value);
    SAGE_CHECK_CUDA(query.scalar_type() == at::kFloat8_e4m3fn && key.scalar_type() == at::kFloat8_e4m3fn,
                    "Q/K must be float8_e4m3fn (pre-quantized)");
    SAGE_CHECK_CUDA(value.scalar_type() == at::kBFloat16,
                    "V must be bfloat16 for the FP8-QK + BF16-PV path");
    check_scales(query_scale, key_scale, query.size(0), query.size(2), key.size(2),
                 query.size(1), key.size(1));

    auto out = torch::empty({query.size(0), query.size(1), query.size(2), 128},
                            query.options().dtype(at::kBFloat16));
    auto lse = torch::empty({query.size(0), query.size(2), query.size(1)},
                            query.options().dtype(at::kFloat));
    SageFwdParams params = make_params(query, key, value, query_scale, key_scale, nullptr, out, lse);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    run_sage_fwd_fp8_bf16(params, stream, is_causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse};
}

bool is_htcore1600_built() {
    // This build ships the FP8-PV kernels (FP8 sources are dequantized exactly to
    // FP16 and contracted on the FP32-accumulating MMA, so they run on every
    // htcore generation; the runtime device gate above preserves reference behavior).
    return true;
}

} // namespace sage_attn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace sage_attn;
    m.def("qk_int8_sv_f16_accum_f32_attn", &qk_int8_sv_f16_accum_f32_attn,
          "QK int8 sv f16 accum f32 attn (NHD, head_dim=128)");
    m.def("qk_int8_p_fp8_v_fp8_scaled_attn", &qk_int8_p_fp8_v_fp8_scaled_attn,
          "QK int8 + FP8-PV scaled attn with per-KV-head V scale (htcore1600 series)");
    m.def("qk_fp8_sv_bf16_accum_f32_attn", &qk_fp8_sv_bf16_accum_f32_attn,
          "QK fp8 sv bf16 accum f32 attn (htcore1600 series)");
    m.def("is_htcore1600_built", &is_htcore1600_built,
          "Whether the FP8-PV (htcore1600) kernels are shipped in this build");
}