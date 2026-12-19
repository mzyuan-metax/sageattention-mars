/******************************************************************************
 * Copyright (c) 2024 by SageAttention team.
 * Licensed under the Apache License, Version 2.0 (the "License").
 *
 * SageAttention-Mars quantized attention forward kernel (head_dim=128, NHD layout).
 *
 * Structure: FlashAttention-2-style tiled forward (one CTA per [kBlockM, Hq, B]
 * tile, online softmax in FP32 with exp2), adapted to the Mars HTHPCC execution
 * model (64-lane warps, SDK 16x16x16 MMA atoms, 64KB smem per block):
 *
 *  - QK^T runs on the FP16 MMA atom over exactly-dequantized int8 / e4m3 sources,
 *    so the contraction is the bit-exact integer result (FP32 accumulation).
 *  - Per-block scales are applied after the QK MMA: Q rows use one scale per
 *    128-row group and K columns one scale per 64-column group.  The Python
 *    quantizer produces Q scales at exactly this 128-row granularity
 *    (BLKQ=128, the upstream v2.0.1 default), so production and consumption
 *    are self-consistent on every binding.  The vendor reference deviated on
 *    its fp16 path (BLKQ=64 production vs this 128-row-group consumption);
 *    this port intentionally deviates from the vendor there — see AGENTS.md
 *    §5.1 / §7 "已修复".
 *  - sm_scale is baked into Q by the Python-side quantizer; the kernel applies
 *    only the block scales.
 *  - Causal masking is bottom-right aligned (col j allowed iff j <= Sk - Sq + i).
 *  - The returned LSE is the natural-log LSE of the (possibly K-smoothed) logits;
 *    no smoothing correction is applied (reference behavior).
 ******************************************************************************/

#pragma once

#include <cstdint>
#include <algorithm>

#include "cute/tensor.hpp"

#include <hctlass/hctlass.h>
#include <hctlass/numeric_types.h>

#include "sage_attn_cuda.h"
#include "sage_kernel_traits.h"
#include "sage_utils.h"

namespace sage_attn {

using namespace cute;

constexpr float kMLog2E = 1.4426950408889634f;
constexpr float kLn2    = 0.6931471805599453f;

template<typename ElementQKIn, typename ElementVIn, typename ElementVUse, typename ElementOut,
         bool Is_causal, bool HasVScaled, typename KernelTraits>
__global__ void sage_qk_fwd_kernel(const SageFwdParams params) {
    constexpr int kBlockM = KernelTraits::kBlockM;
    constexpr int kBlockN = KernelTraits::kBlockN;
    constexpr int kHeadDim = KernelTraits::kHeadDim;
    using ElementQKCompute = typename KernelTraits::ElementQKCompute;

    extern __shared__ char smem_raw[];
    ElementQKCompute* sQ = reinterpret_cast<ElementQKCompute*>(smem_raw);
    ElementQKCompute* sK = sQ + kBlockM * kHeadDim;
    ElementVUse* sV = reinterpret_cast<ElementVUse*>(sK + kBlockN * kHeadDim);

    const int tidx = threadIdx.x;
    const int bidb = blockIdx.z;
    const int bidh = blockIdx.y;
    const int m_block = blockIdx.x;

    const int h_kv_ratio = params.h_q / params.h_kv;
    const int kv_head = bidh / h_kv_ratio;

    const int q_row_base = m_block * kBlockM;
    const int q_rows_valid = min(kBlockM, params.seqlen_q - q_row_base);

    // ---- Q tile: gmem (int8/e4m3) -> dequant -> smem (fp16), row-predicated ----
    {
        const ElementQKIn* q_src = reinterpret_cast<const ElementQKIn*>(params.q_ptr)
            + bidb * params.q_batch_stride + bidh * params.q_head_stride
            + q_row_base * params.q_row_stride;
        for (int idx = tidx; idx < kBlockM * kHeadDim; idx += blockDim.x) {
            const int r = idx / kHeadDim;
            const int c = idx % kHeadDim;
            sQ[idx] = (r < q_rows_valid)
                ? dequant_to_half<ElementQKIn>(q_src[r * params.q_row_stride + c])
                : ElementQKCompute(0);
        }
    }

    // Q block scale: row i consumes q_scale[b, h, i / 128]; every row of this CTA
    // shares the group index (m_block * kBlockM) / 128.  This matches the
    // Python quantizer's BLKQ=128 production granularity (self-consistent;
    // the vendor reference's fp16 path produced BLKQ=64 scales instead).
    const int q_scale_blk = q_row_base / 128;
    const float q_scale_val = params.q_scale_ptr[(bidb * params.h_q + bidh) * params.q_scale_blocks + q_scale_blk];

    // ---- MMA setup ----
    typename KernelTraits::TiledMmaQK tiled_mma_qk;
    typename KernelTraits::TiledMmaPV tiled_mma_pv;
    auto thr_mma_qk = tiled_mma_qk.get_thread_slice(tidx);
    auto thr_mma_pv = tiled_mma_pv.get_thread_slice(tidx);

    Tensor sQt = make_tensor(make_smem_ptr(sQ), typename KernelTraits::SmemLayoutQK{});
    Tensor sKt = make_tensor(make_smem_ptr(sK), typename KernelTraits::SmemLayoutKV{});
    Tensor sVt = make_tensor(make_smem_ptr(sV), typename KernelTraits::SmemLayoutVTransposed{});

    auto tSrQ = thr_mma_qk.partition_fragment_A(sQt);   // (MMA, MMA_M, MMA_K)
    auto tSrK = thr_mma_qk.partition_fragment_B(sKt);   // (MMA, MMA_N, MMA_K)
    auto tOrVt = thr_mma_pv.partition_fragment_B(sVt);  // (MMA, MMA_N=D/16, MMA_K=kBlockN/16)

    auto smem_tiled_copy_Q = make_tiled_copy_A(typename KernelTraits::SmemCopyAtomQK{}, tiled_mma_qk);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    auto tSsQ = smem_thr_copy_Q.partition_S(sQt);
    auto smem_tiled_copy_K = make_tiled_copy_B(typename KernelTraits::SmemCopyAtomQK{}, tiled_mma_qk);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    auto tSsK = smem_thr_copy_K.partition_S(sKt);
    auto smem_tiled_copy_V = make_tiled_copy_B(typename KernelTraits::SmemCopyAtomV{}, tiled_mma_pv);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    auto tOsVt = smem_thr_copy_V.partition_S(sVt);

    auto acc_o = partition_fragment_C(tiled_mma_pv, Shape<Int<kBlockM>, Int<kHeadDim>>{});  // (MMA, MMA_M, D/16)
    clear(acc_o);

    // Row statistics (fp32). All lanes sharing a row hold identical values after
    // the Partialreduce64 updates below.
    Tensor m_i = make_tensor<float>(make_shape(size<1>(acc_o)));
    Tensor l_i = make_tensor<float>(make_shape(size<1>(acc_o)));
    #pragma unroll
    for (int mi = 0; mi < size<1>(acc_o); ++mi) { m_i(mi) = -INFINITY; l_i(mi) = 0.0f; }

    // Identity layouts for coordinate-driven masking / epilogue stores.
    auto cS = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
    auto tScS = thr_mma_qk.partition_C(cS);
    auto cO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
    auto tOcO = thr_mma_pv.partition_C(cO);

    const int k_row_base_max = params.seqlen_k;
    int n_block_max = cute::ceil_div(k_row_base_max, kBlockN);
    if constexpr (Is_causal) {
        // Bottom-right alignment: row i attends to col j <= Sk - Sq + i.
        n_block_max = std::min(n_block_max,
            cute::ceil_div(params.seqlen_k - params.seqlen_q + (m_block + 1) * kBlockM, kBlockN));
    }

    for (int n_block = 0; n_block < n_block_max; ++n_block) {
        const int n_row_base = n_block * kBlockN;
        const int n_rows_valid = min(kBlockN, params.seqlen_k - n_row_base);

        // ---- K tile (dequant -> fp16 smem) + V tile (convert -> smem) ----
        {
            const ElementQKIn* k_src = reinterpret_cast<const ElementQKIn*>(params.k_ptr)
                + bidb * params.k_batch_stride + kv_head * params.k_head_stride
                + n_row_base * params.k_row_stride;
            const ElementVIn* v_src = reinterpret_cast<const ElementVIn*>(params.v_ptr)
                + bidb * params.v_batch_stride + kv_head * params.v_head_stride
                + n_row_base * params.v_row_stride;
            for (int idx = tidx; idx < kBlockN * kHeadDim; idx += blockDim.x) {
                const int r = idx / kHeadDim;
                const int c = idx % kHeadDim;
                if (r < n_rows_valid) {
                    sK[idx] = dequant_to_half<ElementQKIn>(k_src[r * params.k_row_stride + c]);
                    sV[idx] = v_source_to_use<ElementVIn, ElementVUse>(v_src[r * params.v_row_stride + c]);
                } else {
                    sK[idx] = ElementQKCompute(0);
                    sV[idx] = ElementVUse(0);
                }
            }
        }
        __syncthreads();

        // ---- QK^T (exact integer contraction via FP16 MMA + FP32 accum) ----
        auto acc_s = partition_fragment_C(tiled_mma_qk, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA, MMA_M, kBlockN/16)
        clear(acc_s);
        gemm(acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma_qk,
             smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K);

        // ---- Dequantize: S *= q_scale[group] * k_scale[col block] ----
        const float k_scale_val = params.k_scale_ptr[(bidb * params.h_kv + kv_head) * params.k_scale_blocks + n_block];
        const float dq_scale = q_scale_val * k_scale_val;
        #pragma unroll
        for (int v = 0; v < size<0>(acc_s); ++v) {
            #pragma unroll
            for (int mi = 0; mi < size<1>(acc_s); ++mi) {
                #pragma unroll
                for (int ni = 0; ni < size<2>(acc_s); ++ni) {
                    acc_s(v, mi, ni) *= dq_scale;
                }
            }
        }

        // ---- Masking: K tail (j >= Sk) and causal (j > Sk - Sq + i) ----
        #pragma unroll
        for (int v = 0; v < size<0>(acc_s); ++v) {
            #pragma unroll
            for (int mi = 0; mi < size<1>(acc_s); ++mi) {
                #pragma unroll
                for (int ni = 0; ni < size<2>(acc_s); ++ni) {
                    const auto coord = tScS(v, mi, ni);
                    const int i_g = q_row_base + get<0>(coord);
                    const int j_g = n_row_base + get<1>(coord);
                    bool masked = (j_g >= params.seqlen_k);
                    if constexpr (Is_causal) {
                        masked = masked || (j_g > params.seqlen_k - params.seqlen_q + i_g);
                    }
                    if (masked) { acc_s(v, mi, ni) = -INFINITY; }
                }
            }
        }

        // ---- Online softmax update (FA2 pattern, exp2 space) ----
        MaxOp<float> max_op;
        SumOp<float> sum_op;
        #pragma unroll
        for (int mi = 0; mi < size<1>(acc_o); ++mi) {
            // Tile row max over this thread's fragment values, then across the
            // 4 lanes sharing the row.
            float m_cur = -INFINITY;
            #pragma unroll
            for (int v = 0; v < size<0>(acc_s); ++v) {
                #pragma unroll
                for (int ni = 0; ni < size<2>(acc_s); ++ni) {
                    m_cur = max_op(m_cur, acc_s(v, mi, ni));
                }
            }
            m_cur = Partialreduce64::run(m_cur, max_op);

            const float m_old = m_i(mi);
            const float m_new = max_op(m_old, m_cur);
            const float scale_old = (m_old == -INFINITY) ? 0.0f : exp2f((m_old - m_new) * kMLog2E);

            // Rescale the running output accumulator.
            #pragma unroll
            for (int v = 0; v < size<0>(acc_o); ++v) {
                #pragma unroll
                for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                    acc_o(v, mi, ni) *= scale_old;
                }
            }

            // P = exp2((S - m_new) * log2e); the two-term form keeps (-inf) cases NaN-free.
            const float m_scaled = (m_new == -INFINITY) ? 0.0f : m_new * kMLog2E;
            float l_cur = 0.0f;
            #pragma unroll
            for (int v = 0; v < size<0>(acc_s); ++v) {
                #pragma unroll
                for (int ni = 0; ni < size<2>(acc_s); ++ni) {
                    const float p = exp2f(acc_s(v, mi, ni) * kMLog2E - m_scaled);
                    acc_s(v, mi, ni) = p;
                    l_cur += p;
                }
            }
            l_cur = Partialreduce64::run(l_cur, sum_op);
            l_i(mi) = l_i(mi) * scale_old + l_cur;
            m_i(mi) = m_new;
        }

        // ---- PV: P (regs, FP16/BF16) @ V^T (smem) -> acc_o (FP32 accum) ----
        auto rP = convert_type<ElementVUse>(acc_s);
        auto tOrP = make_tensor(rP.data(),
            convert_layout_acc_Aregs<typename KernelTraits::TiledMmaPV>(rP.layout()));
        gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma_pv, smem_tiled_copy_V, smem_thr_copy_V);
        __syncthreads();
    }

    // ---- Epilogue: normalize, optional per-head V scale, store O and LSE ----
    ElementOut* o_base = reinterpret_cast<ElementOut*>(params.o_ptr)
        + bidb * params.o_batch_stride + bidh * params.o_head_stride;
    float* lse_base = params.lse_ptr + bidb * params.lse_batch_stride + bidh * params.lse_head_stride;

    #pragma unroll
    for (int mi = 0; mi < size<1>(acc_o); ++mi) {
        const float l = l_i(mi);
        const bool has_rows = (l > 0.0f);
        const float o_scale = has_rows ? (1.0f / l) : 0.0f;
        #pragma unroll
        for (int v = 0; v < size<0>(acc_o); ++v) {
            #pragma unroll
            for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                acc_o(v, mi, ni) *= o_scale;
            }
        }
        if constexpr (HasVScaled) {
            const float v_scale = params.v_scale_ptr[bidb * params.h_kv + kv_head];
            #pragma unroll
            for (int v = 0; v < size<0>(acc_o); ++v) {
                #pragma unroll
                for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                    acc_o(v, mi, ni) *= v_scale;
                }
            }
        }
        // Natural-log LSE of the (smoothed) logits; rows without any valid column
        // (fully masked / K tail) report -inf.
        const float lse_val = has_rows ? (m_i(mi) + log2f(l) * kLn2) : -INFINITY;
        const int row_g = q_row_base + get<0>(tOcO(_0{}, mi, _0{}));
        if (row_g < params.seqlen_q) { lse_base[row_g] = lse_val; }
    }

    auto rO = convert_type<ElementOut>(acc_o);
    #pragma unroll
    for (int v = 0; v < size<0>(rO); ++v) {
        #pragma unroll
        for (int mi = 0; mi < size<1>(rO); ++mi) {
            #pragma unroll
            for (int ni = 0; ni < size<2>(rO); ++ni) {
                const auto coord = tOcO(v, mi, ni);
                const int row_g = q_row_base + get<0>(coord);
                const int d = get<1>(coord);
                if (row_g < params.seqlen_q) {
                    o_base[row_g * params.o_row_stride + d] = rO(v, mi, ni);
                }
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename ElementQKIn, typename ElementVIn, typename ElementVUse, typename ElementOut,
         bool Is_causal, bool HasVScaled, typename KernelTraits = SageKernelTraits<64, 64, 128, 4, ElementVUse>>
void run_sage_qk_fwd_kernel(const SageFwdParams& params, cudaStream_t stream) {
    constexpr int kNThreads = KernelTraits::kNThreads;
    constexpr int kBlockM = KernelTraits::kBlockM;
    const int smem_bytes =
        kBlockM * 128 * (int)sizeof(typename KernelTraits::ElementQKCompute) +
        64 * 128 * (int)sizeof(typename KernelTraits::ElementQKCompute) +
        64 * 128 * (int)sizeof(ElementVUse);

    static bool smem_attr_set = false;
    if (!smem_attr_set) {
        cudaFuncSetAttribute(sage_qk_fwd_kernel<ElementQKIn, ElementVIn, ElementVUse, ElementOut, Is_causal, HasVScaled, KernelTraits>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        smem_attr_set = true;
    }

    dim3 grid(cute::ceil_div(params.seqlen_q, kBlockM), params.h_q, params.batch);
    sage_qk_fwd_kernel<ElementQKIn, ElementVIn, ElementVUse, ElementOut, Is_causal, HasVScaled, KernelTraits>
        <<<grid, kNThreads, smem_bytes, stream>>>(params);
}

} // namespace sage_attn