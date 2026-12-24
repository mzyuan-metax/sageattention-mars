"""SageAttention-Mars real-card verification.

Two reference layers (quantization-aware gating, per the task's dual-track rule):
  1. dequantized-exact reference — attention computed on the int8/e4m3 sources
     dequantized back to fp32 with their block scales. This is the semantic target
     of a quantized attention kernel; the gate is fp16/bf16 compute noise level.
  2. exact fp32 reference — informational: the residual is the intrinsic INT8/FP8
     quantization error (upstream v2.0.1 ships no formal numeric test suite, only
     benchmarks, so no upstream assertion gates exist to inherit).

Consumption pattern under test (self-consistent, upstream v2.0.1 semantics):
Q scales are produced (BLKQ=128) and consumed at the same 128-row-group
granularity; K columns use one scale per 64-column group.  The vendor
reference deviated on its fp16 path (BLKQ=64 production vs 128-row-group
consumption); this port intentionally deviates from the vendor there — see
AGENTS.md §5.1 / §7.  smooth_k subtracts the K mean before quantization and
the returned LSE is the natural-log LSE of the smoothed logits (no correction).

Run (Mars GPU, hpcc torch venv) — normally via the one-click runner:
    bash mars/tests/run_all.sh
or directly:
    CUDA_VISIBLE_DEVICES=0 HPCC_PATH=/opt/hpcc python mars/tests/test_sageattn.py
"""
import itertools
import sys

import torch

D = 128
DEV = "cuda:0"

# tolerance gates (measured noise levels on the target GPU + margin)
GATE_DEQUANT_OUT = 5e-3    # fp16 compute noise vs dequantized-exact reference
GATE_DEQUANT_LSE = 2e-3    # LSE is fp32-accumulated; looser for causal edges
GATE_EXACT_INFO = 2.0      # informational only: intrinsic quantization error
GATE_FP8_OUT = 3e-2        # BF16-PV path (8-bit mantissa P) vs dequantized reference


def dequant_ref_int8(q, k, v, is_causal, smooth_k, BLKQ=128, BLKK=64):
    """Exact fp32 attention on the int8-dequantized Q/K (self-consistent
    semantics: Q scale produced and consumed per 128 rows, K scale per 64
    cols). Inputs HND [B,H,S,D].
    LSE follows the reference contract: natural-log LSE of the SMOOTHED logits
    (the smoothing correction is not applied by the kernel/Python layer)."""
    from sageattention.triton.quant_per_block import per_block_int8
    B, H, Sq, _ = q.shape
    Sk = k.shape[2]
    qn, kn, vn = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
    km = kn.mean(dim=1, keepdim=True) if smooth_k else None
    qi, qs, ki, ks = per_block_int8(qn, kn, km=km, BLKQ=BLKQ, BLKK=BLKK,
                                    sm_scale=D ** -0.5, tensor_layout="NHD")
    qblk = (torch.arange(Sq, device=DEV) // 128).clamp(max=qs.shape[2] - 1)
    kblk = (torch.arange(Sk, device=DEV) // 64).clamp(max=ks.shape[2] - 1)
    qd = (qi.float() * qs[:, :, qblk].permute(0, 2, 1).unsqueeze(-1)).transpose(1, 2)
    kd = (ki.float() * ks[:, :, kblk].permute(0, 2, 1).unsqueeze(-1)).transpose(1, 2)
    # GQA: expand KV heads to query heads for the reference contraction
    if H > k.shape[1]:
        kd = kd.repeat_interleave(H // k.shape[1], dim=1)
    # NOTE: kd stays on the SMOOTHED K (km NOT added back): the reference LSE
    # contract is the LSE of the smoothed logits; O is softmax-shift-invariant.
    s = torch.matmul(qd, kd.transpose(-1, -2))
    if is_causal:
        j = torch.arange(Sk, device=DEV)[None, :]
        i = torch.arange(Sq, device=DEV)[:, None]
        s = s.masked_fill(j > Sk - Sq + i, float("-inf"))
    p = torch.softmax(s, dim=-1)
    vh = vn.float().transpose(1, 2)
    if H > k.shape[1]:
        vh = vh.repeat_interleave(H // k.shape[1], dim=1)
    o = torch.matmul(p, vh)
    lse = torch.logsumexp(s, dim=-1)
    return o, lse  # [B,H,Sq,D], [B,H,Sq]


def exact_ref(q, k, v, is_causal):
    B, H, Sq, _ = q.shape
    Sk = k.shape[2]
    kf, vf = k.float(), v.float()
    if H > k.shape[1]:
        kf = kf.repeat_interleave(H // k.shape[1], dim=1)
        vf = vf.repeat_interleave(H // k.shape[1], dim=1)
    s = torch.matmul(q.float(), kf.transpose(-1, -2)) * (D ** -0.5)
    if is_causal:
        j = torch.arange(Sk, device=DEV)[None, :]
        i = torch.arange(Sq, device=DEV)[:, None]
        s = s.masked_fill(j > Sk - Sq + i, float("-inf"))
    o = torch.matmul(torch.softmax(s, dim=-1), vf)
    return o


def check(name, got, ref, gate, results):
    err = (got.float() - ref.float()).abs().max().item()
    ok = err <= gate
    results.append((name, err, gate, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: maxerr={err:.6f} (gate {gate:g})")
    return ok


def run_int8_grid():
    from sageattention import sageattn
    results = []
    # (B, Hq, Hkv, Sq, Sk, dtype, causal, smooth_k, layout)
    grid = [
        (1, 4, 4, 128, 128, torch.float16, False, True, "HND"),
        (1, 4, 4, 256, 256, torch.float16, False, True, "HND"),
        (1, 4, 4, 256, 256, torch.float16, True, True, "HND"),
        (2, 8, 8, 512, 512, torch.float16, False, True, "HND"),
        (2, 8, 8, 512, 512, torch.float16, True, True, "HND"),
        (1, 4, 2, 256, 256, torch.float16, False, True, "HND"),   # GQA
        (1, 4, 2, 256, 256, torch.float16, True, True, "HND"),    # GQA causal
        (1, 4, 4, 63, 63, torch.float16, False, True, "HND"),     # odd seqlen
        (1, 4, 4, 65, 65, torch.float16, True, True, "HND"),      # odd + causal
        (1, 4, 4, 127, 129, torch.float16, False, True, "HND"),   # Sq != Sk
        (1, 4, 4, 256, 512, torch.float16, False, True, "HND"),   # Sq < Sk non-causal
        (1, 4, 4, 256, 512, torch.float16, True, True, "HND"),    # Sq < Sk causal (bottom-right)
        (3, 4, 4, 192, 192, torch.float16, True, False, "HND"),   # no smoothing
        (1, 4, 4, 256, 256, torch.bfloat16, False, True, "HND"),  # bf16 in -> fp16 out
        (1, 4, 4, 256, 256, torch.bfloat16, True, True, "HND"),
        (1, 4, 4, 256, 256, torch.float16, False, True, "NHD"),   # NHD layout
        (1, 4, 2, 128, 128, torch.bfloat16, False, False, "NHD"),
    ]
    print(f"== INT8-QK + FP16-PV grid ({len(grid)} configs) ==")
    for (B, Hq, Hkv, Sq, Sk, dtype, causal, smooth, layout) in grid:
        torch.manual_seed(B * 7919 + Hq * 31 + Sq + (0 if not causal else 1) + (0 if smooth else 2))
        if layout == "HND":
            q = torch.randn(B, Hq, Sq, D, dtype=dtype, device=DEV)
            k = torch.randn(B, Hkv, Sk, D, dtype=dtype, device=DEV)
            v = torch.randn(B, Hkv, Sk, D, dtype=dtype, device=DEV)
        else:
            q = torch.randn(B, Sq, Hq, D, dtype=dtype, device=DEV)
            k = torch.randn(B, Sk, Hkv, D, dtype=dtype, device=DEV)
            v = torch.randn(B, Sk, Hkv, D, dtype=dtype, device=DEV)
        tag = f"B{B} Hq{Hq}/Hkv{Hkv} Sq{Sq} Sk{Sk} {str(dtype).replace('torch.', '')} causal={int(causal)} smooth={int(smooth)} {layout}"
        out = sageattn(q, k, v, tensor_layout=layout, is_causal=causal, smooth_k=smooth)
        qH = q if layout == "HND" else q.transpose(1, 2)
        kH = k if layout == "HND" else k.transpose(1, 2)
        vH = v if layout == "HND" else v.transpose(1, 2)
        out_cmp = out if layout == "HND" else out.transpose(1, 2)  # refs are HND
        o_ref, lse_ref = dequant_ref_int8(qH, kH, vH, causal, smooth)
        check(tag, out_cmp, o_ref, GATE_DEQUANT_OUT, results)
        # exact fp32 reference: informational (quantization error)
        e_exact = (out_cmp.float() - exact_ref(qH, kH, vH, causal)).abs().max().item()
        results.append((tag + " [exact-fp32 info]", e_exact, GATE_EXACT_INFO, e_exact <= GATE_EXACT_INFO))
        print(f"        exact-fp32 maxerr={e_exact:.6f} (intrinsic quantization error)")
        # lse + dtype contract
        out2, lse = sageattn(q, k, v, tensor_layout=layout, is_causal=causal, smooth_k=smooth, return_lse=True)
        assert lse.dtype == torch.float32 and lse.shape == (B, Hq, Sq), f"bad lse {lse.shape} {lse.dtype}"
        assert torch.equal(out, out2), "return_lse=True changed out"
        lse_err = (lse - lse_ref).abs().max().item()
        results.append((tag + " lse", lse_err, GATE_DEQUANT_LSE, lse_err <= GATE_DEQUANT_LSE))
        print(f"        lse maxerr={lse_err:.6f} (gate {GATE_DEQUANT_LSE:g}); out.dtype={out.dtype}")
    return results


def run_fp8():
    from sageattention import sageattn_fp8
    from sageattention.fp8 import _quantize
    results = []
    B, Hq, Hkv, S = 1, 4, 2, 256
    torch.manual_seed(123)
    q = torch.randn(B, S, Hq, D, dtype=torch.bfloat16, device=DEV)
    k = torch.randn(B, S, Hkv, D, dtype=torch.bfloat16, device=DEV)
    v = torch.randn(B, S, Hkv, D, dtype=torch.bfloat16, device=DEV)

    # 1) default on the target GPU: must raise the htcore1600 gate (reference behavior).
    #    Skipped when SAGE_ATTN_FORCE_FP8=1 lifts the gate by design.
    import os
    if os.environ.get("SAGE_ATTN_FORCE_FP8") != "1":
        try:
            sageattn_fp8(q, k, v, is_causal=False)
            results.append(("fp8 default gate", 0.0, 0.0, False))
            print("  [FAIL] fp8 default: expected RuntimeError, got result")
        except RuntimeError as e:
            ok = "htcore1600" in str(e)
            results.append(("fp8 default gate", 0.0, 0.0, ok))
            print(f"  [{'PASS' if ok else 'FAIL'}] fp8 default raises: {e}")
    else:
        print("  [SKIP] fp8 default gate (SAGE_ATTN_FORCE_FP8=1 lifts it by design)")

    # 2) triton fp8 quantizer sanity (hcTriton float8e4nv path)
    q8, qs = _quantize(q, block=128, multiplier=D ** -0.5)
    assert q8.dtype == torch.float8_e4m3fn and qs.dtype == torch.float32
    deq = q8.float() * qs[:, :, (torch.arange(S, device=DEV) // 128)].permute(0, 2, 1).unsqueeze(-1)
    qerr = (deq - (q.float() * (D ** -0.5))).abs().max().item()
    results.append(("fp8 quantizer roundtrip", qerr, 0.05, qerr < 0.05))
    print(f"  [{'PASS' if qerr < 0.05 else 'FAIL'}] fp8 quantizer roundtrip maxerr={qerr:.6f}")
    return results


def run_fp8_forced():
    """FP8 paths with SAGE_ATTN_FORCE_FP8=1 (verification hook): exercise the
    emulated-FP8 kernels on the target GPU against dequantized references."""
    import os
    if os.environ.get("SAGE_ATTN_FORCE_FP8") != "1":
        print("== FP8 forced-path: SKIP (set SAGE_ATTN_FORCE_FP8=1) ==")
        return []
    from sageattention import sageattn_fp8
    from sageattention.triton.core import sageattn_qk_int8_pv_fp8
    from sageattention.fp8 import _quantize
    from sageattention.triton.quant_per_block import per_block_int8
    results = []
    B, Hq, Hkv, S = 1, 4, 2, 256
    torch.manual_seed(7)
    q = torch.randn(B, S, Hq, D, dtype=torch.bfloat16, device=DEV)
    k = torch.randn(B, S, Hkv, D, dtype=torch.bfloat16, device=DEV)
    v = torch.randn(B, S, Hkv, D, dtype=torch.bfloat16, device=DEV)

    # sageattn_fp8 (FP8-QK + BF16-PV): dequant reference
    q8, qs = _quantize(q, block=128, multiplier=D ** -0.5)
    k8, ks = _quantize(k, block=64, multiplier=1.0)
    qb = (torch.arange(S, device=DEV) // 128)
    kb = (torch.arange(S, device=DEV) // 64)
    qd = (q8.float() * qs[:, :, qb].permute(0, 2, 1).unsqueeze(-1))   # [B,S,Hq,D]
    kd = (k8.float() * ks[:, :, kb].permute(0, 2, 1).unsqueeze(-1))
    Hq_r, Hkv_r = q.shape[2], k.shape[2]
    kd_e = kd.transpose(1, 2)
    v_e = v.float().transpose(1, 2)
    if Hq_r > Hkv_r:
        kd_e = kd_e.repeat_interleave(Hq_r // Hkv_r, dim=1)
        v_e = v_e.repeat_interleave(Hq_r // Hkv_r, dim=1)
    s = torch.matmul(qd.transpose(1, 2), kd_e.transpose(-1, -2))
    ref = torch.matmul(torch.softmax(s, -1), v_e)
    out, lse = sageattn_fp8(q, k, v, is_causal=False, smooth_k=False)
    check("sageattn_fp8 vs dequant-ref", out.transpose(1, 2), ref, GATE_FP8_OUT, results)

    # sageattn_qk_int8_pv_fp8 (INT8-QK + FP8-PV + per-head V scale)
    # q/k/v here are already NHD [B,S,H,D] — feed per_block_int8 with matching layout
    qn, kn, vn = q, k, v
    qi, qsi, ki, ksi = per_block_int8(qn, kn, km=None, BLKQ=128, BLKK=64, sm_scale=D ** -0.5, tensor_layout="NHD")
    from sageattention.fp8 import _quantize_per_head
    v8, vs = _quantize_per_head(vn, multiplier=1.0)
    qd = (qi.float() * qsi[:, :, (torch.arange(S, device=DEV) // 128)].permute(0, 2, 1).unsqueeze(-1)).transpose(1, 2)
    kd = (ki.float() * ksi[:, :, (torch.arange(S, device=DEV) // 64)].permute(0, 2, 1).unsqueeze(-1)).transpose(1, 2)
    vd = v8.float() * vs[:, None, :, None]  # [B,S,Hkv,D] * [B,1,Hkv,1]
    Hq_r, Hkv_r = q.shape[2], k.shape[2]
    if Hq_r > Hkv_r:
        kd = kd.repeat_interleave(Hq_r // Hkv_r, dim=1)
        vd = vd.transpose(1, 2).repeat_interleave(Hq_r // Hkv_r, dim=1)
    else:
        vd = vd.transpose(1, 2)
    s = torch.matmul(qd, kd.transpose(-1, -2))
    ref = torch.matmul(torch.softmax(s, -1), vd)
    out, lse = sageattn_qk_int8_pv_fp8(q, k, v, tensor_layout="NHD", is_causal=False, smooth_k=False, return_lse=True)
    check("qk_int8_pv_fp8 vs dequant-ref", out.transpose(1, 2), ref, GATE_FP8_OUT, results)
    return results


def main():
    assert torch.cuda.is_available(), "CUDA device required"
    print(f"device: {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)}")
    results = []
    results += run_int8_grid()
    results += run_fp8()
    results += run_fp8_forced()
    n_fail = sum(1 for r in results if not r[3])
    print(f"\nTOTAL: {len(results) - n_fail}/{len(results)} passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()