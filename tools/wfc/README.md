# Wind Farm Control result tools

| Script | Python | Purpose |
|---|---|---|
| `run_baselines.py` | ML-Agents env (mlagents 0.30) | Parallel, resumable train + test of the WFC grid and the agent-count scalability runs. Paths at the top of the file. |
| `reference_policies.py` | ML-Agents env | Random / no-op / greedy reference returns: `python reference_policies.py <player.exe> <episodes>` prints one JSON line per task, pattern and policy. |
| `reference_returns.jsonl` | - | Output of `reference_policies.py` for the final player (8 episodes, seed 1234). |
| `extract_scalars.py` | ML-Agents env (needs tensorboard) | Dump all TensorBoard scalars of the runs to one CSV. |
| `make_figures.py` | any Python with matplotlib + pandas | Paper figures and LaTeX tables from that CSV. |

```shell
python tools/wfc/extract_scalars.py results results/wfc_scalars.csv WindFarmControl WindFarmControl_agent_count
python tools/wfc/make_figures.py results/wfc_scalars.csv tools/wfc/reference_returns.jsonl <out_dir>
```
