# Wildfire Environment

<a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/MARL_GNN_Wind-Farm_Description.png" height="auto" width="auto" style="border-radius:10px" alt="WindFarm"></a>

<br>

||||
| --- | --- | --- |
|**Setup**| **Goal:** | The agents must learn to `balance limited resources` across the watch towers. Available resources are an illustration of the predicted wild fire severeness and have to be distributed across all watch towers in preperation for a possible approaching wild fire. |
| | **Agents:** | By default the environment contains `9 agents` with same Behavior Parameters. |
|**Observation(s)**|**Visual Observation Space:**|`None`|
||**Vector Observation Space:** |`12 float values`, corresponding to normalized 2D vectors: position, orientation and local wind direction, over `two observation stacks`.|
|**Action(s) Space**|**Continous Action(s):**| `None`|
||**Discrete Action(s):**| `1 branch` with `3 possible actions`. In branch 1, action 0 is ideling, 1 is rotate right and 2 is rotate left.|
|**Reward(s)**|**Agent Reward Function:**| Individual Agents receive a reward in the `range` between `+1.0` and `+0.0`. `+1.0` for `orienting themselves in parallel against the wind direction` and `+0.0` for `orienting 90 degree sideways to the wind direction`. If they `orient themselves more than 90 degree against the wind direction` they receive a reward of `-1.0`.|
---

<br>

# Environment Parameter(s)

```yaml
environment_parameters:
  # training: 0 false, 1 true
  training: 0
  ...
```

<br>

# Benchmarks:

## Hivex Reforestation 2023 Benchmark (Current)

#TODO: fix content
```yaml
environment_parameters:
  training: 1
  ...
```

#TODO: fix content
| Arena Count | Pattern | Turbine Count | Agent Count | Mean Reward* | Model | Paper | Reults | Rank |
| - | - | - | - | - | - | - | - | - |
| `1` | `Default` | | | `2000` | `oracle` |
| `1` | `Default` | `8` | `8` | `x` | `Multi-Agent Communication Broadcasting` | | | `x` |
| `1` | `Default` | `8` | `8` | `x` | `Multi-Agent No Communcation Baseline` | | | `x` |

*Mean Reward over `3e6` Time-Steps

---

<br>

#TODO: fix content
### Example training using ML-Agents:

It is also possible to use Unitys ML-Agents `mlagents-learn` package, please add the following `Environment Parameters` at the top of your `config.yaml`:

```yaml
environment_parameters:
  training: 1
  arena_count: 1
  pattern: 0
  turbine_count: 8
  reset_turbine_rotation: 1
```

### Training:

```shell
mlagents-learn config/ppo/WindFarm.yaml --env=environments/WindFarm/hivex_WindFarm_x86_64 --run-id=WindFarm_baseline --no-graphics
```

### Testing:

We are testing our policy with `1e6` time-steps. To test with `mlagents-learn` set `learning_rate` to `0` in your `config.yaml` file and `initialize-from` your training run.

```yaml
learning_rate: 0
learning_schedule: constant
```

```shell
mlagents-learn config/ppo/WindFarm_Test.yaml --env=environments/WindFarm/hivex_WindFarm_x86_64 --initialize-from=results/WindFarm_baseline --run-id=WindFarm_baseline_test --no-graphics
```

<br>

Please submit your results as a PR to this repository in the results folder and `Mean Reward` over `1e6` time-steps as comment.

<br>

# Paper(s):

The Power of Communication in a Distributed Multi-Agent System: https://arxiv.org/abs/2111.15611

<br>

# Video Material:

[![Wind Farm](https://img.youtube.com/vi/sjjBpFkaTGw&t/0.jpg)](https://www.youtube.com/watch?v=sjjBpFkaTGw&t)
