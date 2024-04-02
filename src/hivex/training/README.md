## Example Usage

### Training agents with [UnityEnvironment](https://github.com/Unity-Technologies/ml-agents) (Environment Interface | Learning Framework)

#### UnityEnvironment | Random

```shell
cd <hivex_root>
python tests/unity_environment_train/test_unity_environment_random_actions.py
```

### Training agents with [ML-Agents](https://github.com/Unity-Technologies/ml-agents) (Environment Interface | Learning Framework)

#### UnityEnvironment | ML-Agents

```shell
cd <hivex_root>
mlagents-learn tests/ml_agents_train/config/WindFarm.yaml --env=environments/WindFarm/hivex_WindFarm_x86_64 --run-id="Windfarm_training_01"
```

### Training agents with [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (Environment Interface | Learning Framework)

#### Stable-Baselines3 VecEnv | Stable-Baselines3

```shell
cd <hivex_root>
pip install -e .[stable-baselines3]
```
```shell
python tests/stable_baselines3_vec_env_train/test_vec_env_train_ppo.py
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
python tests/test_unity_dm_env/utilities/test_dm_env_test.py
```

### Training agents with [RLLib](https://github.com/ray-project/ray)(Environment Interface | Learning Framework)

```shell
cd <hivex_root>
pip install -e .[rllib]
pip install -e .[pettingzoo]
```

#### [PettingZoo ParallelEnv (AEC)](https://github.com/Farama-Foundation/PettingZoo) | Random

```shell
cd <hivex_root>
python tests/pettingzoo_parallel_env_train/test_parallel_env_random_actions.py
```