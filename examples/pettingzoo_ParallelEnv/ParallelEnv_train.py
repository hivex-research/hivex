from torch import rand
from hivex.python.pettingzoo_ParallelEnv import HivexParallelEnvWrapper
from mlagents_envs.environment import UnityEnvironment
import numpy as np
import random

from stable_baselines3 import PPO


def train():
    unity_env = UnityEnvironment(
        "./environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe",
        no_graphics=True,
    )

    env = HivexParallelEnvWrapper(unity_env=unity_env, max_cycles=100)

    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=6000)

    # TODO: add save model etc. https://github.com/deepmind/meltingpot/blob/main/examples/pettingzoo/sb3_train.py

    env.close()
    print("Closed environment")


if __name__ == "__main__":
    train()
