<div align="center">
  <img src="docs/images/hivex_thumbnail.png"
      style="border-radius:20px"
      alt="hivex header image"/>
</div>

# hivex

*Real-World Multi-Agent Reinforcement Learning problems, potentially yielding a high positive impact on society when solved.*

## About

The motivation of the hivex suite is to provide advanced  reinforcement learning benchmarking environments with an emphasis on: (1) ***real-world*** scenarios, (2) ***multi-agent*** systems, (3) investigating problems and solutions with ***high impact on society***, (4) ***cooperation and communication*** mechanisms.

## Available Environments

|Thumbnail|Title|Domain|Paper|Env Name|
|-----|-----|-----|-----|-----|
|<a href="url"><img src="https://ai.philippsiedler.com/wp-content/uploads/2021/11/210527_Multi-Agent-Wind-Turbine-Farm_Thumbnail_04.jpg" height="auto" width="150" style="border-radius:10px" alt="Wind Farm"></a>|Windfarm Orientation Optimisation|Distributed Energy Grids|[Link](https://arxiv.org/abs/2111.15611)<br>(Neurips'21)|<code>"WindFarm"</code>|
|<a href="url"><img src="https://ai.philippsiedler.com/wp-content/uploads/2022/02/MA_WT_thumb.png" height="auto" width="150" style="border-radius:10px" alt="Wildfire"></a>|Wildfire-Management<br>Resource Distribution|Catastrophe Management|[Link](https://arxiv.org/abs/2204.11350)<br>(ICLR'22)|<code>"Wildfire"</code>|
|<a href="url"><img src="https://ai.philippsiedler.com/wp-content/uploads/2022/11/thumbnail_1602_803_v5.jpg" height="auto" width="150" style="border-radius:10px" alt="Reforestation"></a>|Drone based<br>Reforestation|Autonomous Nature Preservation|[Link](https://arxiv.org/abs/2211.15414)<br>(Neurips'22)|<code>"Reforestation"</code>|
|<a href="url"><img src="https://ai.philippsiedler.com/wp-content/uploads/2023/04/opc_thumbnail-1.jpg" height="auto" width="150" style="border-radius:10px" alt="Ocean Plastic Collector"></a>|Ocean Plastic<br>Cleanup|Autonomous oceans<br>and marine systems preservation|[Link](https://arxiv.org/abs/2304.05872)<br>(ICLR'23)|<code>"OceanPlasticCollector"</code>|
<br>

## Pytest Status on Windows and Linux

![testing hivex](https://github.com/philippds/hivex/actions/workflows/hivex_tests.yml/badge.svg)

## Installation

`hivex` can be installed from PyPI using `pip`:

```shell
pip install hivex
```

Installation extra requirement parameters:

```shell
pip install hivex[stable_baselines3,pettingzoo,dm_env,rllib,dev]
```

Local editable extra requirements parameters:

```shell
pip install -e .[stable_baselines3,pettingzoo,dm_env,rllib,dev]
```


### Manual install using conda virtual environment

The installation steps are
as follows:

1. Create and activate a virtual environment, e.g.:

    ```shell
    conda create -n hivex python=3.9
    conda activate hivex
    ```

2.  Install `hivex`:
    ```shell
    git clone -b main https://github.com/philippds/hivex
    cd hivex
    pip install -e .
    ```

3. Test the `hivex` installation using `pytest`:
    ```shell
    pip install -e .[dev]
    pytest tests/test_hivex.py
    ```

### More manual installation

Requirements are split to different files:

The `base` is required.
`requirements/base.txt:` required under all circumstances.

Optional dev tools.
`requirements/dev.txt:` for testing, development, packaging and API documentation building.

Choose any one of `dm_env`, `pettingzoo`, `rllib` or `stable_baselines3` to use wrapper and run example scripts.
`requirements/dm_env.txt:` needed for the [dm_env](https://github.com/deepmind/dm_env) wrapper and example script.
`requirements/pettingzoo.txt:` needed for the [PettingZoo ParallelEnv (AEC)](https://github.com/Farama-Foundation/PettingZoo) wrapper and example script.
`requirements/rllib.txt:` needed for the [RLLib](https://github.com/ray-project/ray) wrapper and example script.
`requirements/stable_baselines3.txt:` needed for the [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) wrapper and example script.

## Example Usage

### Training agents with [UnityEnvironment](https://github.com/Unity-Technologies/ml-agents) (Environment Interface | Learning Framework)

#### UnityEnvironment | Random

```shell
cd <hivex_root>
python examples/unity_environment_train/unity_environment_random_actions.py
```

### Training agents with [ML-Agents](https://github.com/Unity-Technologies/ml-agents) (Environment Interface | Learning Framework)

#### UnityEnvironment | ML-Agents

```shell
cd <hivex_root>
mlagents-learn examples/ml_agents_train/config/WindFarm.yaml --env=environments/WindFarm/hivex_WindFarm_x86_64 --run-id="Windfarm_training_01"
```

### Training agents with [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (Environment Interface | Learning Framework)

#### Stable-Baselines3 VecEnv | Stable-Baselines3

```shell
cd <hivex_root>
pip install -e .[stable-baselines3]
```
```shell
python examples/stable_baselines3_vec_env_train/vec_env_train_ppo.py
```

#### [Gym](https://github.com/openai/gym) | Random

```shell
cd <hivex_root>
python examples/gym_train/gym_random_actions.py
```

#### [dm_env](https://github.com/deepmind/dm_env) | Random


```shell
cd <hivex_root>
python examples/dm_env_train/dm_env_random_actions.py
```

Interface Test (Optional)
```shell
cd <hivex_root>
python hivex/unity_dm_env/utilities/dm_env_test.py
```

### Training agents with [RLLib](https://github.com/ray-project/ray) (Linux Only) (Environment Interface | Learning Framework)

```shell
cd <hivex_root>
pip install -e .[rllib]
pip install -e .[pettingzoo]
```

#### [PettingZoo ParallelEnv (AEC)](https://github.com/Farama-Foundation/PettingZoo) | Random

```shell
cd <hivex_root>
python examples/pettingzoo_parallel_env_train/parallel_env_random_actions.py
```

## Documentation

Full documentation is available
[here](hivex/docs/html/wrappers/index.html)

## Citing HiveX

If you use hivex in your work, please cite:

```bibtex
@inproceedings{siedler2023hivex,
    title={HIVEX - High Impact Multi-Agent Environments},
    author={Philipp D. Siedler},
    year={2022},
    journal={},
    organization={}
}
```