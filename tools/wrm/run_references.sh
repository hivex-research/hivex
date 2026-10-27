#!/bin/bash
# usage: tools/wrm/run_references.sh <player.exe> <out.jsonl> [episodes] [extra k=v,...]
# Reference returns for every task x level x policy, 6 players in parallel, time scale 100.
EXE="$1"; OUT="$2"; EP=${3:-8}; EXTRA=${4:-}
PY=/c/Users/pdsie/anaconda3/envs/hivex-research-mlagents/python.exe
cd "$(dirname "$0")/../.."
w=100; n=0
for t in 0 1 2; do for l in 1 2 3 4 5; do for p in noop random rule; do
  w=$((w+1)); n=$((n+1))
  (WRM_TS=100 timeout 1800 $PY tools/wrm/reference_returns.py "$EXE" $t $l $p $EP $w "time_scale=100${EXTRA:+,$EXTRA}" 2>/dev/null | tail -1 >> "$OUT") &
  if (( n % 6 == 0 )); then wait; fi
done; done; done
wait
