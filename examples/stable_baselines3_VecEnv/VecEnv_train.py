from mlagents_envs.environment import UnityEnvironment
from stable_baselines3 import PPO
import torch as th

from hivex.python.stable_baselines3_VecEnv import *


def train():
    unity_env = UnityEnvironment(
        "./environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe",
        no_graphics=True,
    )

    env = HivexVecEnvWrapper(env=unity_env)

    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=6000)

    # TODO: add save model etc. https://github.com/deepmind/meltingpot/blob/main/examples/pettingzoo/sb3_train.py

    env.close()
    print("Closed environment")


if __name__ == "__main__":
    train()
