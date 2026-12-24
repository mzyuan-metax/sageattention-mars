"""API-contract test: input validation, documented error types, and the
reference-identical runtime gating behavior.

Contract items (all must hold on the test device):
  C1  sageattn rejects tensor_layout other than HND/NHD          -> ValueError
  C2  sageattn rejects rank != 4                                 -> ValueError
  C3  sageattn rejects head_dim != 128                           -> ValueError
  C4  sageattn rejects dtype other than fp16/bf16 (incl. mixed)  -> ValueError
  C5  sageattn rejects Hq % Hkv != 0                             -> ValueError
  C6  sageattn rejects mismatched K/V shapes                     -> ValueError
  C7  sageattn_varlen raises NotImplementedError (reference: same)
  C8  FP8-PV path gated on non-htcore1600 devices                -> RuntimeError
      with the reference message (verified only when SAGE_ATTN_FORCE_FP8 != 1)
  C9  FP8-QK path gated likewise                                 -> RuntimeError
      with the reference message (same condition as C8)
  C10 sageattn_fp8 requires BF16 Q/K/V                           -> ValueError
  C11 INT8-QK + FP16-PV path is NHD-only at the triton layer     -> AssertionError
  C12 LSE contract: return_lse yields fp32 [B, Hq, Sq]; output
      unchanged vs the no-LSE call (determinism)

Exit code 0 = all checks pass.
"""
import os
import sys

import torch

RESULTS = []
D = 128


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def expect_raises(name, exc_type, fn, msg_contains=None):
    try:
        fn()
    except exc_type as e:
        if msg_contains is not None and msg_contains not in str(e):
            check(name, False, f"wrong message: {e}")
        else:
            check(name, True, str(e)[:80])
    except Exception as e:  # noqa: BLE001
        check(name, False, f"wrong exception {type(e).__name__}: {e}")
    else:
        check(name, False, "no exception raised")


def main():
    assert torch.cuda.is_available(), "CUDA device required"
    dev = "cuda:0"
    from sageattention import sageattn, sageattn_varlen, sageattn_fp8
    from sageattention.triton.core import sageattn_qk_int8_pv_fp16

    torch.manual_seed(0)
    B, Hq, Hkv, S = 1, 4, 4, 64
    q = torch.randn(B, S, Hq, D, dtype=torch.float16, device=dev)
    k = torch.randn(B, S, Hkv, D, dtype=torch.float16, device=dev)
    v = torch.randn(B, S, Hkv, D, dtype=torch.float16, device=dev)

    # C1-C7: input validation on the public dispatcher
    expect_raises("C1 bad tensor_layout", ValueError,
                  lambda: sageattn(q, k, v, tensor_layout="NCH"))
    expect_raises("C2 rank != 4", ValueError,
                  lambda: sageattn(q[0], k[0], v[0], tensor_layout="NHD"))
    expect_raises("C3 head_dim != 128", ValueError,
                  lambda: sageattn(q[..., :64], k[..., :64], v[..., :64],
                                   tensor_layout="NHD"))
    expect_raises("C4 fp32 dtype rejected", ValueError,
                  lambda: sageattn(q.float(), k.float(), v.float(), tensor_layout="NHD"))
    # Hq=4 vs Hkv=3 -> 4 % 3 != 0 (invalid GQA split)
    k3 = torch.randn(B, S, 3, D, dtype=torch.float16, device=dev)
    v3 = torch.randn(B, S, 3, D, dtype=torch.float16, device=dev)
    expect_raises("C5 Hq % Hkv != 0", ValueError,
                  lambda: sageattn(q, k3, v3, tensor_layout="NHD"))
    expect_raises("C6 K/V shape mismatch", ValueError,
                  lambda: sageattn(q, k, v[:, :, :2], tensor_layout="NHD"))
    expect_raises("C7 sageattn_varlen NotImplementedError", NotImplementedError,
                  lambda: sageattn_varlen(q, k, v,
                                          torch.tensor([0, 64], device=dev, dtype=torch.int32),
                                          torch.tensor([0, 64], device=dev, dtype=torch.int32),
                                          64, 64))

    # C8/C9: FP8 runtime gating (only meaningful when the force hook is off)
    force = os.environ.get("SAGE_ATTN_FORCE_FP8") == "1"
    cap = torch.cuda.get_device_capability(0)
    gated = cap not in ((8, 7), (8, 9))
    if force or not gated:
        print("  [SKIP] C8/C9 FP8 gating (SAGE_ATTN_FORCE_FP8=1 or htcore1600 device)")
    else:
        expect_raises("C8 FP8-PV gate message", RuntimeError,
                      lambda: sageattn_fp8(q.to(torch.bfloat16), k.to(torch.bfloat16),
                                           v.to(torch.bfloat16)),
                      msg_contains="htcore1600")
        from sageattention.triton.core import sageattn_qk_int8_pv_fp8
        expect_raises("C9 INT8-QK+FP8-PV gate message", RuntimeError,
                      lambda: sageattn_qk_int8_pv_fp8(q, k, v, tensor_layout="NHD"),
                      msg_contains="htcore1600")

    # C10: sageattn_fp8 requires BF16
    expect_raises("C10 fp8 requires BF16", ValueError,
                  lambda: sageattn_fp8(q, k, v))

    # C11: triton fp16 path is NHD-only
    expect_raises("C11 fp16 path NHD-only", AssertionError,
                  lambda: sageattn_qk_int8_pv_fp16(
                      q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(),
                      v.transpose(1, 2).contiguous(), tensor_layout="HND"))

    # C12: LSE contract + determinism
    out1 = sageattn(q, k, v, tensor_layout="NHD")
    out2, lse = sageattn(q, k, v, tensor_layout="NHD", return_lse=True)
    check("C12a LSE dtype/shape", lse.dtype == torch.float32 and lse.shape == (B, Hq, S),
          f"{lse.dtype} {tuple(lse.shape)}")
    check("C12b determinism (return_lse does not perturb out)", torch.equal(out1, out2))
    # LSE of a uniform-logit row equals log(Sk) exactly-ish (informational bound)
    qz = torch.zeros(B, S, Hq, D, dtype=torch.float16, device=dev)
    _, lse0 = sageattn(qz, k, v, tensor_layout="NHD", return_lse=True, smooth_k=False)
    err = (lse0 - torch.log(torch.tensor(float(S), device=dev))).abs().max().item()
    check("C12c zero-Q LSE == log(Sk) (within 5e-2)", err <= 5e-2, f"maxerr={err:.6f}")

    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\nAPI_CONTRACTS: {len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
