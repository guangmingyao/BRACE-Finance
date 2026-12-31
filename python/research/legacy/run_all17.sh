#!/usr/bin/env bash
set -euo pipefail
mkdir -p stage17_results/{records,logs}
python - <<'PY' | xargs -P "${JOBS:-4}" -n3 bash -c 'stem="$0_${1/:/_}_$2"; python run_stage17.py "$0" "$1" "$2" > "stage17_results/logs/$stem.log" 2>&1'
import json
p=json.load(open("protocol17.json"))
for group,spec in p["trials"].items():
    for case,seeds in spec.items():
        for seed in seeds:print(group,case,seed)
PY
