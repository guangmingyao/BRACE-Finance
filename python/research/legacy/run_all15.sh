#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p stage15_results/logs
{
for s in 1245 1345 1445; do echo confirmation F5:100 "$s"; done
for s in 644 744 844; do for c in F4:8 F5:8 F5:50 F5:100; do echo primary "$c" "$s"; done; done
for c in F1:1 F2:8 F3:8; do echo regression "$c" 644; done
} | xargs -P "${JOBS:-4}" -n 3 bash -c '
g="$0"; c="$1"; s="$2"; log="stage15_results/logs/${g}_${c//:/_}_${s}.log"
if test -f "stage15_results/$g/${c//:/_d}_${s}_records.csv"; then exit 0; fi
python run_stage15.py "$g" "$c" "$s" >"$log" 2>&1
'
