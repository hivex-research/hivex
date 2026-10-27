#!/bin/bash
# Exit (and so notify) when a train log of a still-running WRM job has not advanced for 20 minutes,
# or when the run_all script has finished.
cd /d/dev/hivex
while true; do
  if grep -q "all sets done" results/_wrm_run_all.out 2>/dev/null; then echo "run_all finished"; exit 0; fi
  now=$(date +%s)
  for f in $(ls -t results/_wrm_driver/logs/*_train.log 2>/dev/null | head -6); do
    name=$(basename "$f" _train.log)
    grep -q "\[$name\] train rc=" results/_wrm_driver/driver.log && continue
    age=$(( now - $(stat -c %Y "$f") ))
    if [ $age -gt 1200 ]; then echo "STALL: $name log idle for $age s"; exit 1; fi
  done
  sleep 300
done
