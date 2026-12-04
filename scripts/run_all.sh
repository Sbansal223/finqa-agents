#!/usr/bin/env bash
# Run several systems on the final test sample, one after another. Safe to rerun: run_eval resumes.
#   bash scripts/run_all.sh                          # the 8 required systems
#   caffeinate -i bash scripts/run_all.sh team_full single_sc5
# Override the sample size with N, e.g.  N=60 bash scripts/run_all.sh team_full
set -u
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
N="${N:-100}"
SYSTEMS=("$@")
if [ ${#SYSTEMS[@]} -eq 0 ]; then
  SYSTEMS=(single_direct single_cot single_pot single_sc5 single_selfrefine team_full team_no_extractor team_no_code)
fi
[ -f data/test.json ] || python scripts/download_data.py
for s in "${SYSTEMS[@]}"; do
  echo "=== $(date '+%H:%M') starting $s (n=$N) ==="
  python scripts/run_eval.py --system "$s" --split test --n "$N" --seed 448 --workers 2 || echo "!!! $s stopped early; rerun the same command to resume"
done
echo "=== $(date '+%H:%M') done: ${SYSTEMS[*]} ==="
