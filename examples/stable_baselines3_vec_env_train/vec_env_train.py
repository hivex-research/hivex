# Copyright 2022 The HiveX Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or  implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""HiveX stablebaselines3 VecEnv training example."""

from stable_baselines3 import PPO
from hivex.hivex_stable_baselines3_wrapper.hivex_stable_baselines3_vec_env_wrapper import (
    HivexVecEnvWrapper,
)

from hivex.hivex_wrapper_utils.hivex_wrapper_utils import *

ENV_PATH = (
    "./environments/test/hivex_test_env_rolling_ball_win/ML-Rolling-Ball_Unity.exe"
)


def train():
    channel = EnvironmentParametersChannel()
    channel.set_float_parameter("agent_type", 0)
    unity_env = UnityEnvironment(
        file_name=ENV_PATH, worker_id=0, no_graphics=False, side_channels=[channel]
    )
    unity_env.reset()

    vec_env = HivexVecEnvWrapper(unity_env=unity_env)

    model = PPO(policy="MlpPolicy", env=vec_env, verbose=2)  # n_steps=2048
    model.learn(total_timesteps=10000)

    # TODO: add save model etc. https://github.com/deepmind/meltingpot/blob/main/examples/pettingzoo/sb3_train.py

    vec_env.close()
    print("Closed environment")


if __name__ == "__main__":
    train()
