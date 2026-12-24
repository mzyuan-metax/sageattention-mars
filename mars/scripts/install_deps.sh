#!/bin/bash
# install_deps.sh — sageattention-mars 依赖安装（离线感知）
#
# 用法:
#   bash mars/scripts/install_deps.sh [--python <venv-python>] [--wheelhouse <dir>]
#
# 行为:
#   - 离线真卡机（默认）: pip install --no-index --find-links <wheelhouse> --no-deps
#     按 mars/requirements.txt 逐包安装（torch/triton 若已由平台栈经 PYTHONPATH
#     提供则跳过，见 ENV.md）。
#   - wheelhouse 缺省: $HOME/wheelhouse（可按实际物料路径覆盖）。
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$HERE/../requirements.txt"
PY="${PYTHON:-python3}"
WHEELHOUSE="${WHEELHOUSE:-$HOME/wheelhouse}"

while [ $# -gt 0 ]; do
  case "$1" in
    --python) PY="$2"; shift 2 ;;
    --wheelhouse) WHEELHOUSE="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

[ -f "$REQ" ] || { echo "FATAL: requirements file not found: $REQ" >&2; exit 2; }

echo "== dependency check =="
"$PY" - <<'EOF'
import importlib.util, sys
for mod in ("torch", "triton"):
    print(f"  {mod}: {'present' if importlib.util.find_spec(mod) else 'MISSING'}")
EOF

echo ""
echo "== installing from $REQ (offline: --no-index --find-links $WHEELHOUSE) =="
# 逐包安装；已存在且版本匹配的跳过由 --force-reinstall 关闭（幂等：默认不覆盖平台栈）
grep -vE '^\s*#|^\s*$' "$REQ" | while read -r line; do
  pkg="${line%%==*}"
  if "$PY" -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$pkg'.replace('-','_')) else 1)" 2>/dev/null; then
    echo "  [skip] $pkg (already importable)"
  else
    echo "  [install] $line"
    "$PY" -m pip install --no-index --find-links "$WHEELHOUSE" --no-deps "$line" \
      || echo "  [warn] $pkg install failed (check wheelhouse)" >&2
  fi
done

echo ""
echo "== done; verify with: bash mars/tests/run_all.sh (env_probe step) =="
