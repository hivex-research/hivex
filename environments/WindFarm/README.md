# Wind Farm Environment

<a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/MARL_GNN_Wind-Farm_Description.png" height="auto" width="auto" style="border-radius:10px" alt="WindFarm"></a>

<br>

||||
| --- | --- | --- |
|**Setup**| **Goal:** | The agents must learn to generate as much energy as possiple by `orienting the turbine` in parallel against the wind direction. |
| | **Agents:** | By default the environment contains `8 agents` with same Behavior Parameters. |
|**Observation(s)**|**Visual Observation Space:**|`None`|
||**Vector Observation Space:** |`6 float values`, corresponding to normalized 2D vectors: position, orientation and local wind direction.|
|**Action(s)**|**Continous Action(s):**| `None`|
||**Discrete Action(s):**| `1 branch` with `3 possible actions`. In branch 1, action 0 is ideling, 1 is rotate right and 2 is rotate left.|
|**Reward(s)**|**Agent Reward Function:**| Individual Agents receive a reward in the `range` between `+1.0` and `+0.0`. `+1.0` for `orienting themselves in parallel against the wind direction` and `+0.0` for `orienting 90 degree sideways to the wind direction`. If they `orient themselves more than 90 degree against the wind direction` they receive a reward of `-1.0`.|
---

<br>

# Environment Parameter(s)

```yaml
environment_parameters:
  # training: 0 false, 1 true
  training: 0
  arena_count: 1
  # Pattern: 0 Default, 1 Grid, 2 Chain, 3 Circle, 4 Square, 5 Cross,
  # 6 Two_Rows, 7 Field, 8 XMas, 9 Random
  pattern: 0
  turbine_count: 8
  # reset_turbine_rotation: 0 false, 1 true
  reset_turbine_rotation: 1
```

<br>

## Training:

`training` can be either `0` (`false`) or `1` (`true`). When set to `1`, the visual rendering is reduced to a performing version of the environment. Setting the `training` to `0` allows for enhanced visual presentation of trained agents behavior. Default value is `1`.

<br>

## Arena Count:

The `arena_count` indicates the number of arenas in the scene. One arena corresponds to one wind farm. Multiple arenas might reduce training time. Default value is: `1`.

<br>

## Pattern:

|Pattern Name|`pattern`| Diagram | Screnshot|
|-----|-----|-----|-----|
| `Default` | `0` | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_diagrams/Default.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_screenshots/Default.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> |
| `Grid` | `1` | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_diagrams/Grid.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_screenshots/Grid.jpgg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> | 
| `Chain` | `2` | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_diagrams/Chain.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_screenshots/Chain.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> |
| `Circle` | `3` | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_diagrams/Circle.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_screenshots/Circle.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> |
| `Square` | `4` | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_diagrams/Square.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_screenshots/Square.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> |
| `Cross` | `5` | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_diagrams/Cross.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_screenshots/Cross.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> |
| `Two_Rows` | `6` | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_diagrams/Two_Rows.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_screenshots/TwoRows.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> |
| `Field` | `7` | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_diagrams/Field.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_screenshots/Field.jpg.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> |
| `XMas` | `8` | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_diagrams/XMas.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> | <a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/WindFarm/pattern_screenshots/XMas.jpg" height="auto" width="150" style="border-radius:10px" alt="WindFarm"></a> |
| `Random` | `9` |

Default value is: `0`

<br>

## Turbine Count:

The `turbine_count` indicates the number wind turbines in a single wind farm, i.e. the wind farm size. Default value is: `8`.

## Turbine Rotation Reset:

When an episode comes to an end, all wind turbines are re-rotated to (0, 0) when `reset_turbine_rotation` is set to `1`. Otherwise the current rotation of a turbine will be carried over to the next episode. Default value is: `1`.

<br>

# Benchmarks:

## WindFarm 2022 Benchmark (Current)

```yaml
environment_parameters:
  training: 1
  arena_count: 1
  pattern: 0
  turbine_count: 8
  reset_turbine_rotation: 1
```

*Mean Reward over `1e6` Time-Steps

| Arena Count | Pattern | Turbine Count | Agent Count | Mean Reward* | Model | Paper | Reults | Rank |
| - | - | - | - | - | - | - | - | - |
| `1` | `Default` | | | `2000` | `oracle` |
| `1` | `Default` | `8` | `8` | `x` | `Multi-Agent Communication by Choice` | | | `x` |
| `1` | `Default` | `8` | `8` | `x` | `Multi-Agent Communication Broadcasting` | | | `x` |
| `1` | `Default` | `8` | `8` | `x` | `Multi-Agent baseline` | | | `x` |
||
| `1` | `Default` | `8` | `1` | `x` | `Single-Agent baseline` | | | `x` |

---

<br>

### Contribute to WindFarm 2022 Benchmark**

### Example training using `Hivex Wrappers`:**

```python
# Step 1: Set Environment Parameters
channel = EnvironmentParametersChannel()
channel.set_float_parameter("training", 1)
channel.set_float_parameter("arena_count", 1)
channel.set_float_parameter("pattern", 0)
channel.set_float_parameter("turbine_count", 8)
channel.set_float_parameter("reset_turbine_rotation", 1)

# Step 2: Instantiate Unity Environment
unity_env = UnityEnvironment(
    file_name=ENV_PATH, worker_id=0, no_graphics=False, side_channels=[channel]
)

# test...
# test

# Step 3: Reset Unity Environment
unity_env.reset()

# Step 4: Wrap to dm_env, gym, parallel_env, or vec_env
hivex_dm_env = HivexDmEnvWrapper(unity_env=unity_env)
hivex_gym_env = HivexGymWrapper(unity_env=unity_env)
hivex_parallel_env = HivexParallelEnvWrapper(unity_env=unity_env)
hivex_vec_env = HivexVecEnvWrapper(unity_env=unity_env)
```

<br>

### Example training usinmg ML-Agents:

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
mlagents-learn config/ppo/WindFarm.yaml --env=D:\dev\hivex_project\builds\Multi-Agent-Wind-Farm\Multi-Agent-Wind-Farm_hivex_8 --run-id=WindFarm_baseline --no-graphics
```

### Testing:

We are testing our policy with `1e6` time-steps. To test with `mlagents-learn` set `learning_rate` to `0` in your `config.yaml` file and `initialize-from` your training run.

```yaml
learning_rate: 0
```

```shell
mlagents-learn config/ppo/WindFarm_Test.yaml --env=D:\dev\hivex_project\builds\Multi-Agent-Wind-Farm\Multi-Agent-Wind-Farm_hivex_8 --initialize-from=results/WindFarm_baseline --run-id=WindFarm_baseline_test --no-graphics
```

<br>

Please submit your results as a PR to this repository in the results folder and `Mean Reward` over `1e6` time-steps as comment.

<br>

## WindFarm 2021 Benchmark (Archived)

This is the benchmark from the [The Power of Communication in a Distributed Multi-Agent System](https://arxiv.org/abs/2111.15611) paper. Communication `by Choice` has `25 / 2000` negative rewards per message sent and `Broadcasting` has a `25` negative reward at the beginning of each episode, equal to one message sent per time-step, as this is the cost for communication in the paper. However the recent build of this environment has no negative reward for communication and turbine orientation is not resetted (`reset_turbine_rotation: 1`) at the end of an episode, therefore please refere to the benchmark table above for work on the `WindFarm` environment.

```yaml
environment_parameters:
  reset_turbine_rotation: 0
```

<br>

*Mean Reward over `1e6` Time-Steps

| Arena Count | Pattern | Turbine Count | Agent Count | Mean Reward* | Model | Paper | Rank |
| - | - | - | - | - | - | - | - |
| `1` | `Default` | | | `2000` | `oracle` | | |
| `1` | `Default` | `8` | `8` | `1790` | `Multi-Agent Communication by Choice` | [The Power of Communication in a Distributed Multi-Agent System](https://arxiv.org/abs/2111.15611) | `1` |
| `1` | `Default` | `8` | `8` | `1756` | `Multi-Agent Communication Broadcasting` | [The Power of Communication in a Distributed Multi-Agent System](https://arxiv.org/abs/2111.15611) | `2` |
| `1` | `Default` | `8` | `8` | `1733` | `Multi-Agent baseline` | [The Power of Communication in a Distributed Multi-Agent System](https://arxiv.org/abs/2111.15611)  | `3` |
||
| `1` | `Default` | `8` | `1` | `1596` | `Single-Agent baseline` | [The Power of Communication in a Distributed Multi-Agent System](https://arxiv.org/abs/2111.15611) | `4` |

---

<br>

# Paper(s):

1. The Power of Communication in a Distributed Multi-Agent System: https://arxiv.org/abs/2111.15611

<br>

# Video Material:

[![Wind Farm](https://img.youtube.com/vi/sjjBpFkaTGw&t/0.jpg)](https://www.youtube.com/watch?v=sjjBpFkaTGw&t)

