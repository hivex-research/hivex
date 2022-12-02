# Wind Farm Environment

<a href="url"><img src="https://github.com/philippds/hivex/tree/main/docs/images/MARL_GNN_Wind-Farm_Description.png" height="auto" width="auto" style="border-radius:10px" alt="WindFarm"></a>

<br>

|||
| --- | --- |
| **Goal:** | The agents must learn to generate as much energy as possiple by `orienting the turbine` in parallel against the wind direction. |
| **Agents:** | By default the environment contains `8 agents` with same Behavior Parameters. |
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

**Environment Parameter(s)**

```yaml
environment_parameters:
  arena_count: 1
  pattern: 0
  turbine_count: 8
```

<br>

**Patterns:**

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

<br>

**Benchmark Mean Reward:**

| Arena Count | Pattern | Turbine Count | Agent Count | Mean Reward | Model | Paper | Rank |
| - | - | - | - | - | - | - | - |
| `1` | `Default` | | | `2000` | `oracle` | | |
| `1` | `Default` | `8` | `8` | `1790` | `Multi-Agent Communication by Choice` | [The Power of Communication in a Distributed Multi-Agent System](https://arxiv.org/abs/2111.15611) | `1` |
| `1` | `Default` | `8` | `8` | `1756` | `Multi-Agent Communication Broadcasting` | [The Power of Communication in a Distributed Multi-Agent System](https://arxiv.org/abs/2111.15611) | `2` |
| `1` | `Default` | `8` | `8` | `1733` | `Multi-Agent baseline` | | `3` |
||
| `1` | `Default` | `8` | `1` | `1596` | `Single-Agent baseline` | [The Power of Communication in a Distributed Multi-Agent System](https://arxiv.org/abs/2111.15611) | `4` |

---

<br>

**Paper(s):**

1. The Power of Communication in a Distributed Multi-Agent System: https://arxiv.org/abs/2111.15611

<br>

**Video Material:**

[![Wind Farm](https://img.youtube.com/vi/sjjBpFkaTGw&t/0.jpg)](https://www.youtube.com/watch?v=sjjBpFkaTGw&t)

