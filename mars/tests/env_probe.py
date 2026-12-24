"""Environment probe for the sageattention-mars functional test suite.

Checks (each printed as PASS/FAIL):
  1. HPCC_PATH set + Mars runtime reachable through torch.cuda
  2. torch / triton importable + versions
  3. sageattention package importable; installed .py files byte-identical to
     the repo tree (stale-install detection — the tested package must
     correspond to the committed source)
  4. native extension sage_attn_cuda imports; all four bindings present
  5. device capability + warp size reported (informational; FP8 gating
     behavior depends on it)

Exit code 0 = all checks pass.
"""
import hashlib
import importlib
import importlib.util
import os
import sys

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    return ok


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    # 1. HPCC runtime
    hpcc = os.environ.get("HPCC_PATH")
    check("HPCC_PATH set", bool(hpcc), hpcc or "<unset>")

    # 2. torch / triton
    try:
        torch = importlib.import_module("torch")
        check("torch import", True, torch.__version__)
        cuda_ok = torch.cuda.is_available()
        check("torch.cuda available", cuda_ok)
        if cuda_ok:
            dev = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(dev)
            cap = torch.cuda.get_device_capability(dev)
            print(f"        device: {props.name} cap={cap} "
                  f"smem/block={getattr(props, 'shared_memory_per_block', '?')} "
                  f"warpSize={torch.cuda.get_device_properties(dev).warp_size}")
        triton = importlib.import_module("triton")
        check("triton import", True, triton.__version__)
    except Exception as e:  # noqa: BLE001
        check("torch/triton import", False, str(e))
        print(f"\nENV_PROBE: {sum(1 for _, ok in RESULTS if ok)}/{len(RESULTS)} passed")
        sys.exit(1)

    # 3. sageattention package + stale-install detection
    try:
        sage = importlib.import_module("sageattention")
        check("sageattention import", True, sage.__version__)
    except Exception as e:  # noqa: BLE001
        check("sageattention import", False, str(e))
        print(f"\nENV_PROBE: {sum(1 for _, ok in RESULTS if ok)}/{len(RESULTS)} passed")
        sys.exit(1)

    pkg_dir = os.path.dirname(os.path.abspath(sage.__file__))
    repo_pkg = os.path.join(repo_root, "sageattention")
    stale = []
    checked = 0
    for dirpath, _dirnames, filenames in os.walk(repo_pkg):
        for fn in sorted(filenames):
            if not fn.endswith(".py"):
                continue
            repo_f = os.path.join(dirpath, fn)
            rel = os.path.relpath(repo_f, repo_root)
            inst_f = os.path.join(pkg_dir, os.path.relpath(rel, "sageattention"))
            if not os.path.exists(inst_f):
                stale.append(f"{rel} (missing in installed package)")
                continue
            checked += 1
            if sha256_file(repo_f) != sha256_file(inst_f):
                stale.append(f"{rel} (content differs)")
    check("installed package == repo tree", not stale,
          f"{checked} files compared" + ("" if not stale else "; STALE: " + "; ".join(stale)))

    # 4. native extension bindings
    try:
        ext = importlib.import_module("sage_attn_cuda")
        required = [
            "qk_int8_sv_f16_accum_f32_attn",
            "qk_int8_p_fp8_v_fp8_scaled_attn",
            "qk_fp8_sv_bf16_accum_f32_attn",
            "is_htcore1600_built",
        ]
        missing = [n for n in required if not hasattr(ext, n)]
        check("sage_attn_cuda bindings", not missing,
              "all 4 present" if not missing else f"missing: {missing}")
        if hasattr(ext, "is_htcore1600_built"):
            print(f"        is_htcore1600_built() = {ext.is_htcore1600_built()}")
    except Exception as e:  # noqa: BLE001
        check("sage_attn_cuda import", False, str(e))

    # 5. flash_attn (optional; only needed by the bench step)
    fa_spec = importlib.util.find_spec("flash_attn")
    print(f"  [INFO] flash_attn available: {fa_spec is not None} (bench baseline)")

    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\nENV_PROBE: {len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
