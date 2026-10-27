@echo off
rem Full OPC experiment set, one job set after the other (each resumable):
rem main grid (4 tasks x 3 seeds), ablations, agent counts, held-out tests.
cd /d D:\dev\hivex
set PY=C:\Users\pdsie\anaconda3\envs\hivex-research-mlagents\python.exe
%PY% tools\opc\run_baselines.py 6 main
%PY% tools\opc\run_baselines.py 6 ablation
%PY% tools\opc\run_baselines.py 6 agent_count
%PY% tools\opc\run_baselines.py 6 heldout
echo ALL SETS FINISHED >> results\_opc_driver\driver.log
