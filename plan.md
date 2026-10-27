# Plan: Add MAPPO, QMIX, HAPPO Baselines (TorchRL)

## TL;DR

Migrate packaging to **uv + `pyproject.toml`**, then implement four MARL
algorithms — **PPO (IPPO), MAPPO, QMIX, HAPPO** — in a single PyTorch-native
framework: **TorchRL**. The implementation reuses the existing HIVEX PettingZoo
`ParallelEnv` wrapper. No RLlib, no HARL, no Ray.

## Environments

Five HIVEX environments, each with its own task/difficulty grid:

| Env | Short | Grid parameters | Actions |
|-----|-------|-----------------|---------|
| WindFarmControl | WFC | `pattern` [0-8], `task` [0,1] | discrete |
| WildfireResourceManagement | WRM | `difficulty` [1-10], `task` [0-2] | discrete |
| OceanPlasticCollection | OPC | `task` [0-3] | discrete |
| DroneBasedReforestation | DBR | `difficulty` [1-10], `task` [0-6] | continuous + discrete |
| AerialWildfireSuppression | AWS | `difficulty` [1-10], `task` [0-8] | continuous + discrete |

QMIX is discrete-action only, so it runs on **WFC, WRM, OPC**.

## Key decisions

- **Single framework: TorchRL.** No RLlib / HARL / Ray.
- **uv + `pyproject.toml`** replaces `setup.py`, `metadata.py`, and
  `requirements/*.in` + pip-compile-multi.
- **Python 3.10** — the ceiling for ML-Agents 0.30 and a floor for modern
  TorchRL typing.
- **PettingZoo ≥ 1.24** — required by `torchrl.envs.PettingZooWrapper`.
- **Global state = concatenation of all agents' observations**, returned by the
  wrapper's `state()` (needed for MAPPO/QMIX centralized components).
- **QMIX**: discrete only (WFC, WRM, OPC); `MultiDiscrete` branches flattened to
  a single `Discrete`.

## Phases

### Phase 0 — Packaging migration (uv)
- Create `pyproject.toml`: core deps (`mlagents`, `numpy`, `torch`, `wandb`,
  `python-dotenv`, `tqdm`, `typer`, `pyyaml`) + optional groups
  (`torchrl`, `pettingzoo`, `dev`, `test`).
- Delete `setup.py`, `metadata.py`, `requirements/`, `hivex.egg-info`.
- Add `.python-version` (3.10); run `uv lock`.

### Phase 1 — TorchRL pipeline infrastructure
- Update the PettingZoo wrapper to the v1.24+ API (5-tuple `step`, gymnasium
  spaces) and implement `state()` (concatenated agent obs).
- `torchrl/envs.py` — env factory wrapping `HivexParallelEnvWrapper` via
  `torchrl.envs.PettingZooWrapper`.
- `torchrl/train_test_pipeline.py` — generic pipeline: takes an algorithm name,
  iterates the task/difficulty/run grid, logs to wandb.
- Experiment YAMLs (one per environment) + per-algorithm hyperparameter YAMLs
  (`ppo.yaml`, `mappo.yaml`, `qmix.yaml`, `happo.yaml`).

### Phase 2 — PPO (IPPO)
`algorithms/ppo.py` — `MultiAgentMLP` policy + `ClipPPOLoss` + GAE, parameters
shared across agents; decentralized critic.

### Phase 3 — MAPPO (centralized critic)
`algorithms/mappo.py` — as PPO, but the value network consumes the global state
from `state()`.

### Phase 4 — QMIX
`algorithms/qmix.py` — per-agent Q-networks + `QMixer` + replay buffer + target
network. Flatten `MultiDiscrete` → `Discrete`. WFC/WRM/OPC only.

### Phase 5 — HAPPO
`algorithms/happo.py` — sequential per-agent PPO updates with an accumulated
importance-sampling ratio, on top of TorchRL's `ClipPPOLoss`.

### Phase 6 — Integration
- `algorithms/__init__.py` — registry mapping name → trainer.
- `run_baselines.py` — typer CLI to select algorithms/envs, with base-port
  management for concurrent Unity instances.

## Commit plan (13 commits)

1. `chore: add pyproject.toml with uv`
2. `chore: remove setup.py, metadata.py, requirements/, egg-info`
3. `chore: add uv.lock and .python-version`
4. `feat(env): update PettingZoo wrapper to v1.24 API + state()`
5. `feat(torchrl): add env factory`
6. `feat(torchrl): add train/test pipeline`
7. `feat(torchrl): add experiment configs`
8. `feat(torchrl): add algorithm hyperparameter configs`
9. `feat(torchrl): implement PPO (IPPO)`
10. `feat(torchrl): implement MAPPO`
11. `feat(torchrl): implement QMIX`
12. `feat(torchrl): implement HAPPO`
13. `feat(torchrl): add algorithm registry + CLI`

## Verification

- `uv sync` + `uv run pytest` pass.
- Smoke test: PettingZoo env → TorchRL wrapper → assert `TensorDict` shapes.
- Per-algorithm: 1 iteration on WindFarmControl, verify loss + logging.
- Full runs: 3 train × 3 test per algorithm/env/task/difficulty.

## Risks

- **Dependency compatibility.** ML-Agents 0.30 pins old `numpy`/`protobuf`/
  `torch`; TorchRL needs a modern `torch`/`tensordict`. Resolving all three in
  one Python 3.10 environment is the main risk — the lock step may need version
  juggling.
- **Unity binaries required.** End-to-end runs need the HIVEX Unity builds, which
  are not in the repo; only a rolling-ball test env is available for smoke tests.
- **HAPPO correctness.** The custom sequential importance-ratio accumulation
  needs careful testing.
