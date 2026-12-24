#!/bin/bash
# Vendor-oracle comparison grid: for each config, run the reference vendor wheel
# (~/venv-sage-vendor) and the ported wheel (~/venv-sage) with identical seeded
# inputs, then compare outputs.
#
# Usage: bash tests/run_oracle_grid.sh [workdir]
set -u
WD="${1:-$HOME/sage-audit/oracle_grid}"
mkdir -p "$WD"
TESTS="$(cd "$(dirname "$0")" && pwd)"

export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$HOME/fa-venv/lib/python3.12/site-packages"
export HPCC_PATH=/opt/hpcc
export CUDA_VISIBLE_DEVICES=0

VENDOR_PY="$HOME/venv-sage-vendor/bin/python"
MINE_PY="$HOME/venv-sage/bin/python"
CMP="$TESTS/oracle_compare.py"

# config: seed b hq hkv sq sk dtype causal smooth layout
CONFIGS=(
  "42 1 4 4 128 128 fp16 0 1 HND"
  "42 1 4 4 256 256 fp16 0 1 HND"
  "42 1 4 4 256 256 fp16 1 1 HND"
  "7  2 8 8 512 512 fp16 0 1 HND"
  "7  2 8 8 512 512 fp16 1 1 HND"
  "11 1 4 2 256 256 fp16 0 1 HND"
  "11 1 4 2 256 256 fp16 1 1 HND"
  "13 1 4 4 63 63 fp16 0 1 HND"
  "13 1 4 4 65 65 fp16 1 1 HND"
  "17 1 4 4 127 129 fp16 0 1 HND"
  "17 1 4 4 256 512 fp16 0 1 HND"
  "19 1 4 4 256 512 fp16 1 1 HND"
  "23 3 4 4 192 192 fp16 1 0 HND"
  "29 1 4 4 256 256 bf16 0 1 HND"
  "29 1 4 4 256 256 bf16 1 1 HND"
  "31 1 4 4 256 256 fp16 0 1 NHD"
  "31 1 4 2 128 128 bf16 0 0 NHD"
  "37 1 8 4 1024 1024 fp16 1 1 HND"
)

PASS=0; FAIL=0
for cfg in "${CONFIGS[@]}"; do
  read -r seed b hq hkv sq sk dtype causal smooth layout <<< "$cfg"
  tag="s${seed}_b${b}_hq${hq}_hkv${hkv}_sq${sq}_sk${sk}_${dtype}_c${causal}_sm${smooth}_${layout}"
  args="--seed $seed --b $b --hq $hq --hkv $hkv --sq $sq --sk $sk --dtype $dtype --causal $causal --smooth $smooth --layout $layout"
  "$VENDOR_PY" "$TESTS/oracle_dump.py" $args --out "$WD/vendor_$tag.pt" > "$WD/vendor_$tag.log" 2>&1
  vrc=$?
  "$MINE_PY" "$TESTS/oracle_dump.py" $args --out "$WD/mine_$tag.pt" > "$WD/mine_$tag.log" 2>&1
  mrc=$?
  if [ $vrc -ne 0 ] || [ $mrc -ne 0 ]; then
    echo "[RUNFAIL] $tag (vendor rc=$vrc mine rc=$mrc)"
    FAIL=$((FAIL+1))
    continue
  fi
  res=$("$MINE_PY" "$CMP" "$WD/vendor_$tag.pt" "$WD/mine_$tag.pt" --gate 5e-3 2>&1 | tail -1)
  if echo "$res" | grep -q PASS; then
    echo "[PASS] $tag: $res"
    PASS=$((PASS+1))
  else
    echo "[FAIL] $tag: $res"
    FAIL=$((FAIL+1))
  fi
done
echo "ORACLE_GRID: PASS=$PASS FAIL=$FAIL"