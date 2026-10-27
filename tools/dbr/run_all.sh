#!/bin/bash
# Phase 5 for Drone-Based Reforestation: main grid, ablations, agent counts, held-out levels,
# 6 jobs in parallel, sequentially by set, then a second pass that redoes failed jobs (the driver
# skips finished runs and resumes interrupted ones from their checkpoints).
cd /d/dev/hivex
PY=/c/Users/pdsie/anaconda3/envs/hivex-research-mlagents/python.exe
for pass in 1 2; do
  for set in main ablation agent_count heldout; do
    echo "$(date '+%F %T') pass $pass set $set"
    $PY -u tools/dbr/run_baselines.py 6 $set
  done
done
echo "$(date '+%F %T') all sets done"
