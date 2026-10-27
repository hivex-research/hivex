@echo off
rem Rerun of the jobs that failed in the v7 set on 2026-10-21: one held-out test (port clash at
rem start-up) and two agent-count runs (training thread died of an out-of-memory error).
cd /d D:\dev\hivex
set PY=C:\Users\pdsie\anaconda3\envs\hivex-research-mlagents\python.exe
%PY% tools\opc\run_baselines.py 1 heldout
%PY% tools\opc\run_baselines.py 2 agent_count
echo RERUN FINISHED >> results\_opc_driver\driver.log
