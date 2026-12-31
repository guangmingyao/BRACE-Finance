#!/usr/bin/env bash
set -euo pipefail
mkdir -p stage18_results/{records,logs}
python - <<'PY' | xargs -P "${JOBS:-4}" -n2 bash -c 'stem="${0/:/_}_$1"; if [ ! -e "stage18_results/records/${0/:/_d}_${1}_records.csv" ]; then python run_stage18.py "$0" "$1" > "stage18_results/logs/$stem.log" 2>&1; fi'
import json
p=json.load(open('protocol18.json'))
for case,seeds in p['seeds'].items():
    for seed in seeds:print(case,seed)
PY
