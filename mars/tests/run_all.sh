#!/bin/bash
# run_all.sh — sageattention-mars one-click functional test runner.
#
# Usage:
#   bash mars/tests/run_all.sh [options]
#
# Options:
#   --fp8-forced   also run the FP8 forced-path tests (sets SAGE_ATTN_FORCE_FP8=1
#                  for that step; on non-htcore1600 devices the default FP8 gate
#                  test is skipped in that mode)
#   --vendor       also run the vendor-reference comparison (requires
#                  $SAGE_VENDOR_PY, default $HOME/venv-sage-vendor/bin/python)
#   --bench        also run the performance benchmark (writes
#                  mars/benchmarks/results-<date>.json)
#   --quick        skip the vendor and bench steps explicitly (default off)
#   -h|--help      show this help
#
# Environment:
#   HPCC_PATH            auto-exported to /opt/hpcc when unset (Mars runtime)
#   CUDA_VISIBLE_DEVICES respected (GPU selection; the suite itself always uses
#                        the masked device cuda:0).  Default: 0.
#   SAGE_PY              python interpreter running the suite (default: python3)
#   SAGE_VENDOR_PY       vendor reference venv python (default: $HOME/venv-sage-vendor/bin/python)
#
# Shared-machine GPU discipline (recommended):
#   flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh ...
#
# Relative-path note: all test modules live in this directory; the repo root is
# resolved as $HERE/../.. (this file is mars/tests/run_all.sh).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

# ---- auto-export HPCC_PATH (must precede torch import) ----
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY="${SAGE_PY:-python3}"
VENDOR_PY="${SAGE_VENDOR_PY:-$HOME/venv-sage-vendor/bin/python}"

FP8_FORCED=0
RUN_VENDOR=0
RUN_BENCH=0
while [ $# -gt 0 ]; do
  case "$1" in
    --fp8-forced) FP8_FORCED=1; shift ;;
    --vendor)     RUN_VENDOR=1; shift ;;
    --bench)      RUN_BENCH=1; shift ;;
    --quick)      RUN_VENDOR=0; RUN_BENCH=0; shift ;;
    -h|--help)    sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)"; exit 2 ;;
  esac
done

# ---- repo structure self-check (relative paths) ----
if [ ! -f "$ROOT/setup.py" ] || [ ! -d "$ROOT/sageattention" ] || [ ! -d "$ROOT/csrc" ]; then
  echo "FATAL: repo structure not found at $ROOT (expected setup.py + sageattention/ + csrc/)" >&2
  exit 2
fi

STEP=0
FAIL_STEPS=0
run_step() {
  local name="$1"; shift
  STEP=$((STEP+1))
  echo ""
  echo "=============================================================="
  echo "STEP $STEP: $name"
  echo "=============================================================="
  if "$@" 2>&1; then
    echo "STEP $name: PASS"
  else
    echo "STEP $name: FAIL (rc=$?)"
    FAIL_STEPS=$((FAIL_STEPS+1))
  fi
}

echo "repo root : $ROOT"
echo "python    : $PY"
echo "HPCC_PATH : $HPCC_PATH"
echo "GPU       : CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (masked cuda:0)"

# 1. environment probe (includes installed-package == repo-tree check)
run_step "env_probe" "$PY" "$HERE/env_probe.py"

# 2. API surface (all public entry points + signatures + bindings)
run_step "api_surface" "$PY" "$HERE/api_surface.py"

# 3. operators: INT8-QK + FP16-PV grid (17 configs vs dequantized reference)
run_step "ops_int8_grid" "$PY" "$HERE/test_sageattn.py"

# 4. API contracts (input validation, gating messages, LSE contract)
#    Note: in --fp8-forced mode the FP8 gate items self-skip inside the module.
run_step "api_contracts" "$PY" "$HERE/api_contracts.py"

# 5. FP8 quantizer + gated paths (forced mode adds the emulated-FP8 kernel tests)
if [ "$FP8_FORCED" = "1" ]; then
  run_step "ops_fp8_forced" env SAGE_ATTN_FORCE_FP8=1 "$PY" "$HERE/test_sageattn.py"
else
  echo ""
  echo "[conditional] FP8 forced-path tests skipped (use --fp8-forced;"
  echo "              SAGE_ATTN_FORCE_FP8=1 lifts the htcore1600 device gate)"
fi

# 6. vendor reference comparison (API contract + behavior grid)
if [ "$RUN_VENDOR" = "1" ]; then
  if [ -x "$VENDOR_PY" ]; then
    run_step "vendor_contract" "$PY" "$HERE/vendor_contract.py" --vendor-python "$VENDOR_PY"
  else
    echo ""
    echo "[conditional] vendor comparison skipped: $VENDOR_PY not found"
  fi
else
  echo ""
  echo "[conditional] vendor comparison skipped (use --vendor)"
fi

# 7. performance benchmark (optional)
if [ "$RUN_BENCH" = "1" ]; then
  BENCH_OUT="$ROOT/mars/benchmarks/results-$(date +%Y%m%d).json"
  run_step "bench" "$PY" "$HERE/bench_attention.py" --out "$BENCH_OUT"
else
  echo ""
  echo "[conditional] benchmark skipped (use --bench)"
fi

echo ""
echo "=============================================================="
if [ "$FAIL_STEPS" -eq 0 ]; then
  echo "RUN_ALL: PASS ($STEP steps)"
  exit 0
else
  echo "RUN_ALL: FAIL ($FAIL_STEPS of $STEP steps failed)"
  exit 1
fi
