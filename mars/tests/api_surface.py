"""API-surface coverage test: every public entry point of the port exists,
is callable, and matches the documented signature.

Surface under test (the port's full public API, module-for-module identical to
the reference wheel layout):

  sageattention
    ├── sageattn(q, k, v, tensor_layout, is_causal, sm_scale, smooth_k,
    │            return_lse)                     # main dispatcher
    ├── sageattn_varlen(...)                     # NotImplementedError (ref: same)
    └── fp8.sageattn_fp8(q, k, v, *, is_causal, sm_scale, smooth_k)
  sageattention.triton
    ├── core.sageattn_qk_int8_pv_fp16(...)       # INT8-QK + FP16-PV path
    ├── core.sageattn_qk_int8_pv_fp8(...)        # INT8-QK + FP8-PV path (gated)
    ├── core.has_htcore1600_fp8_pv_binding()
    └── quant_per_block.per_block_int8(...)      # hcTriton INT8 quantizer
  sageattention.fp8
    ├── _quantize(x, *, block, multiplier)       # hcTriton e4m3 per-block
    └── _quantize_per_head(x, *, multiplier, block)  # hcTriton e4m3 per-head
  sage_attn_cuda (native, 4 bindings)
    ├── qk_int8_sv_f16_accum_f32_attn
    ├── qk_int8_p_fp8_v_fp8_scaled_attn
    ├── qk_fp8_sv_bf16_accum_f32_attn
    └── is_htcore1600_built

Exit code 0 = all checks pass.
"""
import importlib
import inspect
import sys

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def sig_params(fn):
    return list(inspect.signature(fn).parameters)


def main():
    sage = importlib.import_module("sageattention")
    iface = importlib.import_module("sageattention.sage_attn_interface")
    fp8mod = importlib.import_module("sageattention.fp8")
    core = importlib.import_module("sageattention.triton.core")
    qpb = importlib.import_module("sageattention.triton.quant_per_block")
    ext = importlib.import_module("sage_attn_cuda")

    # --- package exports ---
    for name in ("sageattn", "sageattn_varlen", "sageattn_fp8", "__version__"):
        check(f"sageattention.{name} exported", hasattr(sage, name))
    check("sageattention.__version__ == 2.0.1", sage.__version__ == "2.0.1",
          sage.__version__)

    # --- signatures (documented public contract) ---
    check("sageattn signature",
          sig_params(sage.sageattn) == ["q", "k", "v", "tensor_layout", "is_causal",
                                        "sm_scale", "smooth_k", "return_lse", "kwargs"],
          str(sig_params(sage.sageattn)))
    check("sageattn defaults",
          inspect.signature(sage.sageattn).parameters["tensor_layout"].default == "HND"
          and inspect.signature(sage.sageattn).parameters["is_causal"].default is False
          and inspect.signature(sage.sageattn).parameters["smooth_k"].default is True
          and inspect.signature(sage.sageattn).parameters["return_lse"].default is False)
    check("sageattn_varlen signature",
          sig_params(sage.sageattn_varlen)[:7] == ["q", "k", "v", "cu_seqlens_q",
                                                   "cu_seqlens_k", "max_seqlen_q",
                                                   "max_seqlen_k"],
          str(sig_params(sage.sageattn_varlen)[:7]))
    check("sageattn_fp8 signature (keyword-only tail)",
          sig_params(fp8mod.sageattn_fp8) == ["q", "k", "v", "is_causal", "sm_scale",
                                              "smooth_k"],
          str(sig_params(fp8mod.sageattn_fp8)))
    check("sageattn_qk_int8_pv_fp16 signature",
          sig_params(core.sageattn_qk_int8_pv_fp16)[:6] == ["q", "k", "v",
                                                            "tensor_layout",
                                                            "quantization_backend",
                                                            "is_causal"],
          str(sig_params(core.sageattn_qk_int8_pv_fp16)[:6]))
    check("sageattn_qk_int8_pv_fp8 signature",
          sig_params(core.sageattn_qk_int8_pv_fp8)[:4] == ["q", "k", "v",
                                                           "tensor_layout"],
          str(sig_params(core.sageattn_qk_int8_pv_fp8)[:4]))
    check("per_block_int8 signature",
          sig_params(qpb.per_block_int8) == ["q", "k", "km", "BLKQ", "BLKK",
                                             "sm_scale", "tensor_layout"],
          str(sig_params(qpb.per_block_int8)))
    check("per_block_int8 BLKQ default 128 (self-consistent granularity)",
          inspect.signature(qpb.per_block_int8).parameters["BLKQ"].default == 128)
    check("_quantize signature (kw-only)",
          sig_params(fp8mod._quantize) == ["x", "block", "multiplier"],
          str(sig_params(fp8mod._quantize)))
    check("_quantize_per_head signature",
          sig_params(fp8mod._quantize_per_head) == ["x", "multiplier", "block"],
          str(sig_params(fp8mod._quantize_per_head)))

    # --- native bindings (4) ---
    for name in ("qk_int8_sv_f16_accum_f32_attn", "qk_int8_p_fp8_v_fp8_scaled_attn",
                 "qk_fp8_sv_bf16_accum_f32_attn", "is_htcore1600_built"):
        check(f"sage_attn_cuda.{name}", callable(getattr(ext, name, None)))

    # --- build-flag / binding-flag contract ---
    check("is_htcore1600_built() is True (FP8 kernels ship in every build)",
          ext.is_htcore1600_built() is True)
    check("has_htcore1600_fp8_pv_binding() is True",
          core.has_htcore1600_fp8_pv_binding() is True)

    # --- module layout matches the reference wheel (5 Python modules) ---
    import sageattention.triton  # noqa: F401
    modules = sorted(m for m in ("sageattention", "sageattention.sage_attn_interface",
                                 "sageattention.fp8", "sageattention.triton",
                                 "sageattention.triton.core",
                                 "sageattention.triton.quant_per_block"))
    imported = []
    for m in modules:
        try:
            importlib.import_module(m)
            imported.append(m)
        except Exception:  # noqa: BLE001
            pass
    check("module layout (5-module reference surface)",
          len(imported) == 6, f"{len(imported)}/6 importable")

    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\nAPI_SURFACE: {len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
