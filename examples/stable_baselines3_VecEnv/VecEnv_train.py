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
from hivex.stable_baselines3.Hivex_stable_baselines3_VecEnv_wrapper import (
    HivexVecEnvWrapper,
)

from hivex.utils.Hivex_wrapper_utils import *

ENV_PATH = (
    "./environments/test/hivex_test_env_rolling_ball_win/ML-Rolling-Ball_Unity.exe"
)


def train():
    unity_env = UnityEnvironment(
        file_name=ENV_PATH,
        no_graphics=True,
        seed=0,
    )

    env = HivexVecEnvWrapper(unity_env=unity_env)

    model = PPO(policy="MlpPolicy", env=env, verbose=1)
    model.learn(total_timesteps=6000)

    # TODO: add save model etc. https://github.com/deepmind/meltingpot/blob/main/examples/pettingzoo/sb3_train.py

    env.close()
    print("Closed environment")


if __name__ == "__main__":
    train()
