#!/usr/bin/env bash
# One-time setup. Run from inside rsi-agent/:  bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"

if [ ! -d "$ROOT/BareSexp/.git" ]; then
  git clone https://github.com/zayarmoekaung/BareSexp.git "$ROOT/BareSexp"
fi

python3 -m pip install --user pytest >/dev/null 2>&1 || python3 -m pip install --break-system-packages pytest

# Optional: TypeScript gates (tsc + vitest) run only if node_modules exists
if command -v npm >/dev/null; then (cd "$ROOT/BareSexp" && npm install --silent) || true; fi

ollama pull qwen3.5:4b
ollama pull qwen3:8b

git init -q 2>/dev/null || true
python3 rsi.py --check
