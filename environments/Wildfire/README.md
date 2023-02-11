# Wildfire Environment

<a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/MARL_GNN_Wind-Farm_Description.png" height="auto" width="auto" style="border-radius:10px" alt="WindFarm"></a>

<br>

|||
| --- | --- |
| **Goal:** | The agents must learn to `balance limited resources` across the watch towers. Available resources are an illustration of the predicted wild fire severeness and have to be distributed across all watch towers in preperation for a possible approaching wild fire. |
| **Agents:** | By default the environment contains `9 agents` with same Behavior Parameters. |
|**Behavior Parameters**|
||
|**Observation(s)**|
|**Visual Observation Space:**| `None`|
|**Vector Observation Space:** |`12 float values`, corresponding to normalized 2D vectors: position, orientation and local wind direction, over `two observation stacks`.|
||
|**Action(s)**|
|**Continous Action(s):**| `None`|
|**Discrete Action(s):**| `1 branch` with `3 possible actions`. In branch 1, action 0 is ideling, 1 is rotate right and 2 is rotate left.|
|**Agent Reward Function:**| Individual Agents receive a reward in the `range` between `+1.0` and `+0.0`. `+1.0` for `orienting themselves in parallel against the wind direction` and `+0.0` for `orienting 90 degree sideways to the wind direction`. If they `orient themselves more than 90 degree against the wind direction` they receive a reward of `-1.0`.|

<br>

**Benchmark Mean Reward:**

| Arena Count | Pattern | Turbine Count | Mean Reward | Model | Rank |
| - | - | - | - | - | - |
| `1` | `Default` | `8` | `0` | `baseline` | `1` |

**Paper(s):**

The Power of Communication in a Distributed Multi-Agent System: https://arxiv.org/abs/2111.15611

