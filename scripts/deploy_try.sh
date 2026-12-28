#!/usr/bin/env bash
# Deploy the public "type your own complaint" endpoint to Vercel.
#
#   bash scripts/deploy_try.sh <a folder linked to the Vercel project>
#
# Only committed files are shipped (git archive), so .env and sanwaad/data
# cannot be uploaded by accident.
set -euo pipefail
OUT="${1:?give a folder to assemble the deploy in}"
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
rm -rf "$OUT/sanwaad"
git archive HEAD sanwaad ':!sanwaad/evals/data' | tar -x -C "$OUT"
cp deploy/try/app.py deploy/try/build.py deploy/try/pyproject.toml deploy/try/vercel.json "$OUT/"
cd "$OUT"
npx --yes vercel@latest deploy --prod --yes </dev/null
