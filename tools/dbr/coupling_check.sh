#!/bin/bash
# Rule-based main task, shared vs private survey map, 1/3/6 drones, plus no-op and random floors.
# usage: coupling_check.sh <player.exe> <out_dir> [level] [episodes] [extra k=v,...]
cd "$(dirname "$0")"
P=$1; OUT=$2; LEVEL=${3:-3}; EP=${4:-4}; EXTRA=${5:-}
PY=/c/Users/pdsie/anaconda3/envs/hivex-research-mlagents/python.exe
SEP=${EXTRA:+,}
mkdir -p "$OUT"
for n in 1 3 6; do for sh in 1 0; do
  DBR_REF_WORKERS=1 DBR_REF_BASE_WORKER=$((100 + n*10 + sh)) timeout 3000 $PY -I reference_policies.py "$P" $EP 0 $LEVEL "agent_count=$n,shared_survey=$sh$SEP$EXTRA" rulebased 2>/dev/null > "$OUT/n${n}_s${sh}.jsonl" &
done; done
DBR_REF_WORKERS=2 DBR_REF_BASE_WORKER=150 timeout 3000 $PY -I reference_policies.py "$P" $EP 0 $LEVEL "$EXTRA" noop,random 2>/dev/null > "$OUT/floors.jsonl" &
wait
cat "$OUT"/*.jsonl | /c/Users/pdsie/anaconda3/python.exe -c "
import json,sys
for l in sys.stdin:
    r=json.loads(l)
    if 'error' in r: print('ERR', r); continue
    print(r['policy'][:5], r['extra'], 'ret %.1f'%r['return'], 'rest',r['Restored Area'],'sd',r['Restored Area sd'],'surv',r['Surveyed Area'],'pods',r['Pods Planted'],'wast',r['Wasted Pods'],'q',r['Mean Pod Quality'],'sort',r['Sorties'],'queue',r['Queue Steps'],'forced',r['Forced Landings'],'Q',r['Restorable Quality'])
"
