#!/bin/bash
# Emits one line per new failed job, every 10 finished jobs, on a stall (no training log written
# for 20 min) and when all sets are done. Failures already in driver.log at start are not repeated.
cd /d/dev/hivex/results/_dbr_driver
key() { md5sum | cut -c1-8; }
seen=$(grep "DONE .*: \(train failed\|test failed\|error\)" driver.log | while read -r l; do echo "$l" | key; done | tr '\n' ' ')
last_ok=$(ls /d/dev/hivex/results/DroneBasedReforestation*/test/*/tested_train_steps.txt 2>/dev/null | wc -l)
while true; do
  now=$(date +%s)
  while read -r l; do
    [ -z "$l" ] && continue
    k=$(echo "$l" | key)
    if [[ "$seen" != *"$k"* ]]; then echo "FAILED: $(echo "$l" | cut -c1-160)"; seen="$seen $k"; fi
  done <<< "$(grep "DONE .*: \(train failed\|test failed\|error\)" driver.log)"
  ok=$(ls /d/dev/hivex/results/DroneBasedReforestation*/test/*/tested_train_steps.txt 2>/dev/null | wc -l)
  if [ $((ok / 10)) -gt $((last_ok / 10)) ]; then echo "progress: $ok runs finished (train + valid test) ($(tail -1 run_all.log | cut -c1-60))"; fi
  last_ok=$ok
  newest=$(ls -t logs/*.log | head -1); m=$(stat -c %Y "$newest")
  if [ $((now - m)) -gt 1200 ] && ! grep -q "all sets done" run_all.log; then echo "STALL: $newest unchanged for $((now - m)) s"; fi
  if grep -q "all sets done" run_all.log; then echo "ALL SETS DONE"; exit 0; fi
  sleep 300
done
