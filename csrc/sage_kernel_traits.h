/******************************************************************************
 * Copyright (c) 2024 by SageAttention team.
 * Licensed under the Apache License, Version 2.0 (the "License").
 *
 * SageAttention-Mars kernel traits: 64-lane-warp tiled MMA over the SDK hctlass
 * 16x16x16 atoms, plain row-major smem tiles (correctness-first; the target GPU allows
 * 64KB smem per block and the tiles here fit with margin).
 ******************************************************************************/

#pragma once

#include <hctlass/hctlass.h>
#include <hctlass/numeric_types.h>

#include "cute/tensor.hpp"

namespace sage_attn {

using namespace cute;

// QK^T always runs on the FP16 MMA atom: int8 / e4m3 sources are dequantized to FP16
// exactly (int8 values and all finite e4m3 values are exactly representable in FP16,
// and the FP32-accumulator MMA computes the products exactly, so the QK result is the
// bit-exact integer contraction — identical to a native int8-MMA path).
// The PV MMA atom follows the V compute element type (FP16 or BF16).
template<int kBlockM_, int kBlockN_, int kHeadDim_, int kNWarps_, typename ElementVUse_>
struct SageKernelTraits {
    using ElementQKCompute = hctlass::half_t;   // QK smem + MMA element (dequantized)
    using ElementVUse = ElementVUse_;           // PV smem + MMA element
    using ElementAccum = float;
    using index_t = int64_t;

    static constexpr int kBlockM = kBlockM_;
    static constexpr int kBlockN = kBlockN_;
    static constexpr int kHeadDim = kHeadDim_;
    static constexpr int kNWarps = kNWarps_;
    static constexpr int kNThreads = kNWarps * 64;  // htcore warps are 64 lanes

    static_assert(kHeadDim == 128, "SageAttention-Mars fwd supports head_dim=128 only");
    static_assert(kBlockM % (kNWarps * 16) == 0);
    static_assert(kBlockN % 16 == 0);

    using MMA_Atom_QK = MMA_Atom<HPCC_16x16x16_F32F16F16F32>;
    using MMA_Atom_PV = std::conditional_t<
        std::is_same_v<ElementVUse, hctlass::bfloat16_t>,
        MMA_Atom<HPCC_16x16x16_F32BF16BF16F32>,
        MMA_Atom<HPCC_16x16x16_F32F16F16F32>>;

    using ValLayoutMNK = Layout<Shape<_1, _1, _1>>;

    // kNWarps warps stacked along M (each warp owns a 16-row slab)
    using TiledMmaQK = TiledMMA<MMA_Atom_QK, Layout<Shape<Int<kNWarps>, _1, _1>>, ValLayoutMNK>;
    using TiledMmaPV = TiledMMA<MMA_Atom_PV, Layout<Shape<Int<kNWarps>, _1, _1>>, ValLayoutMNK>;

    // Plain row-major smem tiles: [rows, kHeadDim], K/D contiguous.
    using SmemLayoutQK = Layout<Shape<Int<kBlockM>, Int<kHeadDim>>,
                                Stride<Int<kHeadDim>, _1>>;
    using SmemLayoutKV = Layout<Shape<Int<kBlockN>, Int<kHeadDim>>,
                                Stride<Int<kHeadDim>, _1>>;
    // Transposed view of the V tile for the PV B-operand: V^T [kHeadDim, kBlockN]
    // with the contraction mode (kBlockN) strided — element V[n, d] sits at n*kHeadDim+d.
    using SmemLayoutVTransposed = Layout<Shape<Int<kHeadDim>, Int<kBlockN>>,
                                         Stride<_1, Int<kHeadDim>>>;

    using SmemCopyAtomQK = Copy_Atom<DefaultCopy, ElementQKCompute>;
    using SmemCopyAtomV = Copy_Atom<DefaultCopy, ElementVUse>;
};

} // namespace sage_attn