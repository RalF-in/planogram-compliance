#!/usr/bin/env bash
# Package the committed repo (no data/, no .git) + local CPU results as PRIVATE dataset <user>/cse437-p5-code.
# bash kaggle/build_code_dataset.sh "message"   (first time: creates; afterwards: new version)
set -euo pipefail
cd "$(dirname "$0")/.."
USER_SLUG=$(kaggle config view | awk '/username/{print $3}')
OUT=build/kaggle_code; rm -rf "$OUT"; mkdir -p "$OUT/repo"
git archive HEAD | tar -x -C "$OUT/repo"
mkdir -p "$OUT/repo/local"
cp outputs/results.json artifacts/thresholds.json "$OUT/repo/local/"
[ -f artifacts/detector/best.pt ] && cp artifacts/detector/best.pt "$OUT/repo/local/"
cat > "$OUT/dataset-metadata.json" <<JSON
{"title": "cse437-p5-code", "id": "$USER_SLUG/cse437-p5-code", "licenses": [{"name": "other"}]}
JSON
if kaggle datasets status "$USER_SLUG/cse437-p5-code" >/dev/null 2>&1; then
  kaggle datasets version -p "$OUT" --dir-mode zip -m "${1:-update}"
else
  kaggle datasets create -p "$OUT" --dir-mode zip
fi
