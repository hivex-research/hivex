<div align="center">
  <img src="docs/images/hivex_thumbnail.png"
      style="border-radius:20px"
      alt="hivex header image"/>
</div>

# HIVEX

_A Multi-Agent Environment Suite for Simulated Ecological Challenges_

## About

The motivation of the hivex suite is to provide advanced reinforcement learning benchmarking environments with an emphasis on: (1) **_real-world_** scenarios, (2) **_multi-agent_** systems, (3) investigating problems and solutions with **_high impact on society_**.

<!-- , (4) **_cooperation and communication_** mechanisms. -->

## Available Environments

Five cooperative multi-agent environments built in Unity with ML-Agents. Agents: the default count, in brackets the range of the agent-count study. Each environment's tasks, rewards and parameters are documented on its page in [hivex-environments](https://github.com/hivex-research/hivex-environments).

| Thumbnail | Environment | Name | Agents | Tasks | Levels / patterns | Observations | Actions | Episode (decisions) |
|---|---|---|---|---|---|---|---|---|
| <a href="https://github.com/hivex-research/hivex-environments/tree/main/environments/Hivex_WindFarmControl/"><img src="docs/images/WindFarmControl_thumb.jpg" height="auto" width="300" style="border-radius:10px" alt="Wind Farm Control"></a> | [Wind Farm Control](https://github.com/hivex-research/hivex-environments/tree/main/environments/Hivex_WindFarmControl/) | `WindFarmControl` | 8 turbines (1–16) | 3 | 9 patterns | vector 31 | 3 discrete (yaw) | 2000 steps (400) |
| <a href="https://github.com/hivex-research/hivex-environments/tree/main/environments/Hivex_WildfireResourceManagement/"><img src="docs/images/WildfireResourceManagement_thumb.jpg" height="auto" width="300" style="border-radius:10px" alt="Wildfire Resource Management"></a> | [Wildfire Resource Management](https://github.com/hivex-research/hivex-environments/tree/main/environments/Hivex_WildfireResourceManagement/) | `WildfireResourceManagement` | 9 towers | 3 | 5 levels | vector 35 | 4 × 3 discrete, masked | 300 (300) |
| <a href="https://github.com/hivex-research/hivex-environments/tree/main/environments/Hivex_DroneBasedReforestation/"><img src="docs/images/DroneBasedReforestation_thumb.jpg" height="auto" width="300" style="border-radius:10px" alt="Drone-Based Reforestation"></a> | [Drone-Based Reforestation](https://github.com/hivex-research/hivex-environments/tree/main/environments/Hivex_DroneBasedReforestation/) | `DroneBasedReforestation` | 3 drones (1–9) | 5 | 5 levels | vector 207, two 32 × 32 cameras | 2 continuous, drop | 2000 steps (400) |
| <a href="https://github.com/hivex-research/hivex-environments/tree/main/environments/Hivex_OceanPlasticCollection/"><img src="docs/images/OceanPlasticCollection_thumb.jpg" height="auto" width="300" style="border-radius:10px" alt="Ocean Plastic Collection"></a> | [Ocean Plastic Collection](https://github.com/hivex-research/hivex-environments/tree/main/environments/Hivex_OceanPlasticCollection/) | `OceanPlasticCollection` | 3 vessels (1–6) | 4 | – | vector 20, 25 × 25 × 2 grid | 2 discrete | 2000 steps (400) |
| <a href="https://github.com/hivex-research/hivex-environments/tree/main/environments/Hivex_AerialWildfireSuppression/"><img src="docs/images/AerialWildfireSuppression_thumb.jpg" height="auto" width="300" style="border-radius:10px" alt="Aerial Wildfire Suppression"></a> | [Aerial Wildfire Suppression](https://github.com/hivex-research/hivex-environments/tree/main/environments/Hivex_AerialWildfireSuppression/) | `AerialWildfireSuppression` | 3 planes (1–12) | 9 | 5 levels | vector 90, 42 × 42 camera | 1 continuous, drop | 3000 steps (600) |

- Players: the [releases](https://github.com/hivex-research/hivex-environments/releases) of hivex-environments, one per environment and version; version `0.0.0` is the suite the paper reports on
- Baseline results: [hivex-results](https://github.com/hivex-research/hivex-results); trained policies: [hivex-checkpoints](https://huggingface.co/hivex-research/hivex-checkpoints) on Hugging Face
- Paper: _HIVEX: A Multi-Agent Environment Suite for Simulated Ecological Challenges_, NeurIPS 2026 Workshop on Trustworthy AI for Good

## Installation

`hivex` uses [uv](https://docs.astral.sh/uv/) and a `pyproject.toml`. Python
**3.10** is required (ML-Agents 0.30 does not support newer versions).

1. Clone the repository:

   ```shell
   git clone git@github.com:hivex-research/hivex.git
   cd hivex
   ```

2. Create the environment and install `hivex` with the extras you need:

   ```shell
   # TorchRL baselines (PPO, MAPPO, QMIX, HAPPO)
   uv sync --extra torchrl --extra pettingzoo --extra test

   # ...or everything, including the dm_env and stable-baselines3 wrappers
   uv sync --extra torchrl --extra pettingzoo --extra test --extra dm_env --extra stable_baselines3
   ```

   uv reads `.python-version` and `uv.lock`, so the resolved dependency set is
   reproducible. Available extras: `torchrl`, `pettingzoo`, `dm_env`,
   `stable_baselines3`, `test`, `dev`.

   On Windows and Linux, `torch` is installed from PyTorch's CUDA 12.8 index
   (`[tool.uv.sources]` in `pyproject.toml`; any NVIDIA driver from 570 on), so
   training uses the GPU when there is one and falls back to the CPU otherwise.

   The wrappers target the current APIs of each framework: `gymnasium` (which
   replaced the discontinued `gym`), `pettingzoo`, `dm_env` and
   `stable-baselines3`.

3. Test the installation using `pytest`:

   ```shell
   uv run pytest tests/test_hivex.py            # framework wrappers
   uv run pytest tests/test_torchrl_baselines.py  # TorchRL baselines
   ```

   Both suites drive the bundled rolling-ball Unity build in `tests/environments`,
   so no extra downloads are required.

## Train and Test the Baseline using ML-Agents

1. The environment players are versioned releases of the [hivex-environments](https://github.com/hivex-research/hivex-environments) repository (`<Name>-v<version>`, with a Windows and a Linux zip each). Every training config names the one it was written for:

   ```yaml
   environment:
     name: DroneBasedReforestation
     version: 0.0.0
   ```

   The player is downloaded into `~/.hivex/environments/` the first time it is used, so nothing has to be fetched by hand. To get it ahead of time, or to check which file is used:

   ```shell
   python -m hivex.environments DroneBasedReforestation 0.0.0
   ```

2. To train against a player you built yourself, either point `HIVEX_ENVIRONMENTS_DIR` at a folder holding `Hivex_<Name>_win` / `Hivex_<Name>_linux` build folders, or set `env_settings.env_path` in the config (a leading slash means relative to `src/hivex/training/baseline/ml_agents`). Both take precedence over the download. Runs record the player they used in their `configuration.yaml` as `env_path`, and the version is part of that path.

3. Start train and test pipeline:

   ```shell
   python src/hivex/training/baseline/ml_agents/train_test_pipeline.py
   ```

### Notes on Aerial Wildfire Suppression

The reworked environment (October 2026) differs from the published one in a few ways that
matter for training:

- The planes' cameras are observations, so with them the player needs graphics in batch mode
  (`no_graphics: false`, `env_args: ["-batchmode"]` in the ML-Agents configs); under
  `--no-graphics` the image is blank. The TorchRL main baseline keeps the camera (a
  convolutional encoder in front of the MLP, see below); `visual_observations: 0` drops it for
  the vector-only ablation and lets the player run with `-nographics`, which the TorchRL
  pipeline passes by itself whenever no camera is observed. A rendering player's memory
  depends on the quality level it is sent: 3-5 GB at the build's own setting, about 0.7 GB at
  the ML-Agents trainer defaults the pipeline sends (`envs.GRAPHICS_ENGINE_CONFIG`).
- Planes decide every 5 steps (`decision_period`); `max_steps`, `summary_freq` and test
  lengths count decisions. An episode is 3000 steps, 600 decisions per plane.
- The return is one quarter the plane's own extinguished trees and three quarters the forest
  the team saves (scaled to percent); the environment logs `Forest Saved`, `Trees
  Extinguished`, `Drops On Fire`, `Crashes`, `Village Reached` and more per episode.
- Reference policies are built in: `reference_policy` 1 (random) or 2 (rule-based);
  `tools/aws/reference_policies.py` collects their returns. `tools/aws/run_baselines.py`
  runs the grid, ablations, agent counts and held-out tests; `tools/aws/make_figures.py`
  makes the paper's figures and tables.
- Env params: `task`, `terrain_elevation`, `agent_count`, `fire_count`, `fire_step`,
  `fire_spread`, `own_weight`, `own_scale`, `wasted_drop_penalty`, `neighbour_observations`,
  `fire_map`, `fire_observation_range`, `visual_observations`, `decision_period`, `seed`.

## Train and Test the Baselines using TorchRL

This is the pipeline the reported baselines come from; the ML-Agents PPO run above is kept
as a cross-check. Four multi-agent algorithms are implemented on top of
[TorchRL](https://pytorch.org/rl/): **PPO** (independent PPO with parameter sharing),
**MAPPO** (centralized critic), **QMIX** (monotonic value factorization) and **HAPPO**
(sequential heterogeneous-agent PPO).

They reuse the same Unity binaries as the ML-Agents baseline (see step 1–2 above).

- **Resumable sweeps.** Every finished run writes a `done.json` into its results folder and
  is skipped by the next invocation, so a crashed or interrupted sweep continues where it
  stopped. `--force` reruns everything.
- **Learning curves.** During training a second player (its own port and seed) evaluates the
  greedy policy for `eval_episodes` episodes every `eval_interval` frames and at frame 0,
  logged as `eval/*` in `metrics.jsonl`. The evaluation with the best mean return also saves
  the policy as `policy_best.pt` (`qnet_best.pt`) next to the final `policy.pt`, with the
  frame and return in `best.json`. The test phase evaluates the best checkpoint on the test
  seed (`test/*`, with `test/checkpoint` naming the file); `test_checkpoint: final` in the
  algorithm config evaluates the final one instead. The budget probe showed why: OPC PPO
  peaked at 1017 and ended at 637, AWS PPO at 33 and -305.
- **Training budget per environment, task and algorithm.** `total_frames` in an experiment
  config replaces the algorithm config's 1M: an int for every run, or a mapping with any of
  `default`, `<algorithm>: int` and `tasks: {<task>: int | {default, <algorithm>}}`, the most
  specific entry winning. `tools/budget_probe.py budgets Env [--write]` derives the mapping
  from the probe curves. `--total-frames` replaces everything.
- **Camera observations.** On AerialWildfireSuppression and DroneBasedReforestation the
  agents also see through cameras. The main baseline experiments
  (`AerialWildfireSuppression_camera.yaml`, `DroneBasedReforestation_camera.yaml`) keep them:
  the wrapper's flat observation is split into the vector part and a uint8 image
  (`envs.SplitPixels`; several cameras of one agent are stacked along the channels), a small
  convolutional encoder (`algorithms.common.PixelEncoder`, three strided 3x3 convolutions and
  a linear layer to `pixel_features`, default 64) feeds the MLP next to the vector, actor and
  critic each with their own encoder, and the players render in batch mode. The experiments
  with `visual_observations: 0` (`AerialWildfireSuppression.yaml`, `DroneBasedReforestation.yaml`)
  are the vector-only ablation and keep the plain MLP.
- **Standardised evaluation.** `uv run python tools/marl_eval_export.py` collects every run
  into `results_torchrl/marl_eval.json`, the input format of
  [marl-eval](https://github.com/instadeepai/marl-eval) (interquartile means, performance
  profiles, probability of improvement, sample-efficiency curves across environments,
  tasks, algorithms and seeds). Install `id-marl-eval` in a separate environment for the
  analysis; its dependency pins are older than this project's.

### Running

The `hivex-baselines` CLI runs the full train/test grid for each
(algorithm, environment) pairing:

```shell
# One algorithm on one environment
uv run hivex-baselines --algorithm ppo --environment WindFarmControl

# Several at once (each pairing gets its own base port)
uv run hivex-baselines -a ppo -a mappo -e WindFarmControl -e OceanPlasticCollection

# Track the runs (trackio, local); train only
uv run hivex-baselines -a happo -e AerialWildfireSuppression \
    --project hivex-baselines --no-test
uv run trackio show --project hivex-baselines   # dashboard in the browser
```

Every run writes `metrics.jsonl` into its results folder regardless. `--project NAME` additionally
sends the metrics to an experiment tracker: [trackio](https://github.com/gradio-app/trackio) by
default (runs stay on your machine under `~/.cache/huggingface/trackio`, no account; runs are
grouped per algorithm and environment, the learning curves are the `eval/*` metrics), or
Weights & Biases with `--tracker wandb`.

Useful options: `--device auto|cpu|cuda` (auto picks CUDA when available), `--base-port 5005`, `--project NAME`, `--tracker trackio|wandb`,
`--train/--no-train`, `--test/--no-test`, `--no-graphics`,
`--total-frames N`, `--algorithm-config PATH`, `--force`, `--threads 1`.

### Verifying a setup before a full sweep

A full sweep is long (see the note below), and a bad environment path, port
clash or unsupported action space will not surface until a run starts. Do a
short smoke run first — `--total-frames` overrides the config, so no files need
editing:

```shell
# Train only, a handful of frames per run, no evaluation.
uv run hivex-baselines -a qmix -e WindFarmControl --total-frames 128 --no-test
```

If that prints losses and writes a checkpoint under `results_torchrl/`, then the
environment binary, action-space handling and logging are all wired up
correctly. Drop `--total-frames`/`--no-test` for the real run.

`--total-frames` only shortens each *run*: the task/difficulty grid is still
swept, and **every permutation launches Unity once**, which dominates the
wall-clock of a short run. For a genuinely fast single-permutation check, copy
the experiment config and cut each `environment_parameters` list down to one
value (e.g. `pattern: [0]`, `task: [0]`) — the grid sizes are otherwise 4
(OceanPlasticCollection) to 45 (AerialWildfireSuppression).

### Calibrating the training budget

`total_frames` in the algorithm configs (1M) was never calibrated. `tools/budget_probe.py`
trains every task once, at one difficulty level or pattern and one seed, with the shipped
budget, one detached pipeline process per algorithm/environment pair, so the `eval/*`
curves in trackio (project `hivex-budget`) show where each pair stops improving:

```shell
uv run python tools/budget_probe.py launch [Env ...] [--max N]   # start (CPU, 20 s apart)
uv run python tools/budget_probe.py status                        # processes, finished runs, latest eval
uv run python tools/budget_probe.py stop
uv run python tools/budget_probe.py budgets [Env ...] [--write]  # the budgets the curves imply
```

`budgets` reads each task/algorithm curve and takes the first evaluation at 90% of the gain
from the first evaluation to the best one, times 1.5 for the difficulty levels or patterns the
probe did not run, rounded up to 100k, at least 300k and at most the probe's 1M; a curve whose
best point is its last one, or that never gained, keeps 1M. `--write` puts the mapping into the
experiment config as `total_frames`.

Processes train on the CPU with one torch thread each (`--threads`): the policies are small
MLPs called on a handful of observations per step, which a GPU or a second thread only slows
down (on a loaded machine a 4-thread learner spent three cores spinning in OpenMP and ran at
half the speed of a 1-thread one), and 18 CUDA contexts plus 36 players on one card that also
drives the desktop ran out of memory. A learner and its player take about a core and a half
together, so about twenty concurrent jobs fill a 32-core machine. A learner keeps 1-4 GB of
tensors live, but torch's CPU allocator on Windows (mimalloc) holds on to the pages it frees,
and a learner left to itself grows to 8-10 GB of commit over hours; the launchers therefore
start every learner with `MIMALLOC_PURGE_DELAY=0`, which keeps an AerialWildfireSuppression
camera learner at about 3.5 GB. Its players take about 1 GB each with the engine settings the
pipeline sends; a vector-only AerialWildfireSuppression player about 0.3 GB.

The players run at Unity time scale 20 unless the experiment passes `time_scale` as an
environment parameter. WildfireResourceManagement steps its physics once per simulated
second, so at 20 it is bound by the clock (20 decisions per second) and its experiment sets
100; the other players simulate faster than the clock already.

### Running the sweep

Every algorithm on every task/difficulty permutation, three seeds: 116 permutations across the
five environments, 324 training runs for WindFarmControl alone. One `hivex-baselines` process
works through a grid run by run, so `tools/sweep.py` splits each algorithm/environment pair into
shards of about ten runs (`--shard i/n`: every n-th run from the i-th; the test phase of a shard
evaluates the runs it trained) and starts one detached process per shard, each on its own port
block:

```shell
uv run python tools/sweep.py launch [Env ...] [--max N] [--shards N]   # start up to N shards, 20 s apart
uv run python tools/sweep.py status [Env ...]                          # runs finished, shards alive, latest eval
uv run python tools/sweep.py stop [Env ...]
uv run python tools/sweep.py watch [Env ...] [--slots 20]               # keep the slots filled until done
```

`launch` skips shards that are running or whose runs all finished, so it is called again as
shards finish; `--max` keeps the machine at the twenty or so processes it can carry. `watch`
does that by itself every ten minutes, filling free slots with budget-probe pairs still to run
and then sweep shards in the order the environments are given; an experiment whose config
has no `total_frames` yet waits for its probe, and new processes start only while the commit
charge and the free physical memory leave a reserve (`--reserve-gb 24 --per-process-gb 6
--reserve-ram-gb 6 --per-process-ram-gb 3`), since learners that page against each other run
at half speed and ones that hit the commit limit die; the commit reserve must also cover
whatever else gets started on the machine while the sweep runs (a game taking 11 GB of commit
killed six learners on 2026-11-12 with a 12 GB reserve). Results
land in the usual `results_torchrl/<algorithm>/<Env>/` folders, the trackio project is
`hivex-<Env>`. The launcher sets `HIVEX_ENVIRONMENTS_DIR` to the local builds in
`ml_agents/dev_environments` unless it is already set; they are the same code as the 0.0.0
releases, so the sweep does not download players.

To try different hyperparameters without touching the shipped configs, copy one
and point at it:

```shell
uv run hivex-baselines -a ppo -e WindFarmControl --algorithm-config my_ppo.yaml
```

For each environment the pipeline sweeps every task/difficulty (or pattern)
combination declared in the experiment config, repeating each one
`train_run_count` times, then evaluates each trained policy `test_run_count`
times. Checkpoints and logs are written to:

```
results_torchrl/<algorithm>/<environment>/{train,test}/<environment>_<params>_run_id_<n>_<mode>/
```

### Algorithm / environment support

QMIX requires discrete actions, so it only applies to the three discrete
environments. The others are continuous or hybrid (continuous + discrete). The PPO family's
policy is a squashed normal (`TanhNormal`, location bounded to +-5 before the squashing,
standard deviation floored at 1e-3) over continuous actions, independent categoricals over
discrete branches, and both at once over a hybrid action (`HybridDistribution`); the first
baseline modelled the discrete branches of a hybrid action as continuous values rounded by
the player, which drove them into the tanh saturation and six budget-probe runs into NaN. An
update whose loss is not finite is dropped and counted (`train/skipped_minibatches`,
`train/skipped_updates`).

| Environment                | Agents | Action space                       | PPO / MAPPO / HAPPO | QMIX |
| -------------------------- | ------ | ---------------------------------- | :-----------------: | :--: |
| WindFarmControl            | 8      | discrete `(3,)`                    |         ✅          |  ✅  |
| WildfireResourceManagement | 9      | discrete `(3,3,3,3)`               |         ✅          |  ✅  |
| OceanPlasticCollection     | 3      | discrete `(2,3)`                   |         ✅          |  ✅  |
| DroneBasedReforestation    | 3      | hybrid (3 continuous + `(2,)`)     |         ✅          |  —   |
| AerialWildfireSuppression  | 3      | hybrid (1 continuous + `(2,)`)     |         ✅          |  —   |

### Configuration

- **Experiments** (env path, seed, run counts, task/difficulty grid):
  `src/hivex/training/baseline/torchrl/configs/experiments/<Environment>.yaml`
- **Hyperparameters** (network, optimization, collection, evaluation):
  `src/hivex/training/baseline/torchrl/configs/algorithms/<algorithm>.yaml`

> **Note on scale.** The default grids are large: 116 task/difficulty
> combinations across the five environments, times `train_run_count: 3`, times
> `total_frames: 1000000` per run. Running *every* algorithm on *every*
> environment is a substantial compute budget. To scope a run down, reduce
> `total_frames` / `train_run_count`, or trim the `environment_parameters` lists
> in the experiment config.

## Citing HIVEX

If you use hivex in your work, please cite:

```bibtex
@inproceedings{siedler_hivex_2026,
    title={{HIVEX}: A Multi-Agent Environment Suite for Simulated Ecological Challenges},
    author={Siedler, Philipp Dominic},
    booktitle={NeurIPS 2026 Workshop on Trustworthy AI for Good},
    year={2026}
}
```
