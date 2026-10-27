#!/usr/bin/env bash
# Watch an OPC driver run: exit with a message when the driver log reaches `until_count`
# occurrences of "all jobs finished", when a job fails, or when a running job's training log
# has not advanced for STALE_MIN minutes (a trainer whose training thread died keeps running
# and never fails on its own). Only driver-log lines after `start_line` are considered, so a
# watch can start after earlier, already handled failures.
#
#   bash tools/opc/watch_driver.sh <until_count> [stale_minutes] [start_line]
LOG=/d/dev/hivex/results/_opc_driver/driver.log
LOGS=/d/dev/hivex/results/_opc_driver/logs
UNTIL=${1:-1}
STALE_MIN=${2:-20}
START=${3:-1}
# only training logs written after the watch began can belong to jobs of this run
MARK=$(mktemp)
while true; do
  recent=$(tail -n +"$START" "$LOG" 2>/dev/null)
  n=$(printf '%s\n' "$recent" | grep -c "all jobs finished")
  if [ "${n:-0}" -ge "$UNTIL" ]; then echo "FINISHED ($n)"; printf '%s\n' "$recent" | tail -3; exit 0; fi
  if printf '%s\n' "$recent" | grep -q -E "failed|error"; then
    echo "FAILED"; printf '%s\n' "$recent" | grep -E "failed|error" | tail -3; exit 1
  fi
  # training logs of jobs that have started but not finished
  for f in $(find "$LOGS" -name "*_train.log" -newer "$MARK" 2>/dev/null); do
    job=$(basename "$f" _train.log)
    printf '%s\n' "$recent" | grep -q "DONE $job:" && continue
    grep -q "Step:" "$f" || continue          # still starting up
    if [ -z "$(find "$f" -mmin -"$STALE_MIN")" ]; then
      echo "STALE: $job (no log line for ${STALE_MIN} min)"; tail -2 "$f" | cut -c1-200; exit 2
    fi
  done
  sleep 120
done
