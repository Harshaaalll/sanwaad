#!/usr/bin/env bash
# Full offline check from Windows, inside WSL Ubuntu.
#
# Windows' app control blocks the unsigned ormsgpack library LangGraph needs,
# so half the suite cannot even be imported there. Run it in WSL instead:
#
#   wsl -d Ubuntu -- bash scripts/test_wsl.sh
#
# The suite is split in two and run side by side. Each half gets its own copy
# of the code, so neither can touch the other's files or your sanwaad/data, and
# .env is left out so nothing reaches a paid model. Two halves, not more: each
# loads the embedding model, and the laptop has 8 GB.
set -uo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$HOME/sanwaad-test"
PY="$ROOT/.venv/bin/python"
export FASTEMBED_CACHE_PATH="$HOME/.cache/fastembed"
unset GOOGLE_API_KEY GEMINI_API_KEY

for part in 0 1; do
  mkdir -p "$ROOT/part$part"
  rsync -a --delete --exclude .venv --exclude .git --exclude .env --exclude __pycache__ \
        --exclude 'sanwaad/data/*' "$SRC/" "$ROOT/part$part/"
done
cd "$ROOT/part0" || exit 1
"$PY" -m ruff check sanwaad tests || exit 1
# First run only: download the model once, before two processes both try to.
[ -d "$FASTEMBED_CACHE_PATH" ] || "$PY" -c "from sanwaad.rag.embedder import embed; embed(['warm'])" || exit 1

run_part() {
  cd "$ROOT/part$1" || return 1
  local files=() i=0 f
  for f in tests/test_*.py; do
    [ $((i % 2)) -eq "$1" ] && files+=("$f")
    i=$((i + 1))
  done
  "$PY" -m pytest "${files[@]}" -q --durations=5 > "$ROOT/part$1.log" 2>&1
}
run_part 0 & a=$!
run_part 1 & b=$!
status=0
wait $a || status=1
wait $b || status=1
tail -n 25 "$ROOT/part0.log" "$ROOT/part1.log"
exit $status
