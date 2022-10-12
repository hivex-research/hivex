import pytest
from pytest import raises
from sys import platform
import random

import hivex
from hivex.hivex_dm_env_wrapper.hivex_dm_env_wrapper import *
from hivex.hivex_dm_env_wrapper.utilities import dm_env_test

from hivex.hivex_gym_wrapper.hivex_gym_wrapper import *

from stable_baselines3 import PPO
from hivex.hivex_stable_baselines3_wrapper.hivex_stable_baselines3_vec_env_wrapper import (
    HivexVecEnvWrapper,
)

from hivex.hivex_pettingzoo_wrapper.hivex_pettingzoo_parallel_env_wrapper import (
    HivexParallelEnvWrapper,
)

from hivex.hivex_wrapper_utils.hivex_wrapper_utils import *


ENV_PATH = ""

# TODO: Test this on WSL
if platform == "linux" or platform == "linux2":
    # Linux
    ENV_PATH = "./environments/test/hivex_test_env_rolling_ball_headless_linux/"
# elif platform == "darwin":
# OS X
# FILE_NAME = "./environments/test/hivex_test_env_rolling_ball_headless_win/ML-Rolling-Ball_Unity.exe"
elif platform == "win32":
    # Windows
    ENV_PATH = "./environments/test/hivex_test_env_rolling_ball_headless_win/ML-Rolling-Ball_Unity.exe"

ID = 0

AGENT_TYPE_PARAMETERS = [0]  # , 1, 2, 3, 4, 5]


def initialize_unity_environment(agentType: int) -> UnityEnvironment:
    global ID
    ID += 1
    channel = EnvironmentParametersChannel()
    channel.set_float_parameter("agent_type", agentType)
    unity_env = UnityEnvironment(
        file_name=ENV_PATH, worker_id=ID, no_graphics=True, side_channels=[channel]
    )

    unity_env.reset()

    return unity_env


@pytest.mark.parametrize("agentType", [])
def test_dm_env(agentType):
    # dm_env_test.check_unity_dm_environment()
    unity_env = initialize_unity_environment(agentType)

    dm_env_env = HivexDmEnvWrapper(unity_env=unity_env)
    StepType = dm_env._environment.StepType

    print_per_step_results = False
    for episode in range(2):
        dm_env_env.reset()
        tracked_agent = 0
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step = 0
        while not done:
            # Generate an action for all agents
            actions = dm_env_env.generate_rnd_actions()

            # Get the new simulation results
            time_step = dm_env_env.step(actions=actions)

            obs = time_step.observation
            rew = time_step.reward
            done = time_step.step_type == StepType.LAST

            episode_rewards += rew

            # Per step print
            if print_per_step_results:
                step += 1
                print(
                    f"step: {step}; agent id: {tracked_agent}; action: {actions[tracked_agent]}; observations: {obs[tracked_agent]}; reward: {rew[tracked_agent]}, done: {done}"
                )
        print(f"Total rewards for episode {episode} is {episode_rewards}")

    dm_env_env.env.close()
    print("Closed environment")


@pytest.mark.parametrize("agentType", [])
def test_gym(agentType):
    # dm_env_test.check_unity_dm_environment()
    unity_env = initialize_unity_environment(agentType)

    gym_env = HivexGymWrapper(unity_env=unity_env)

    print_per_step_results = False
    for episode in range(2):
        gym_env.reset()
        tracked_agent = 0
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step = 0
        while not done:
            # Generate an action for all agents
            actions = gym_env.generate_rnd_actions()

            # Get the new simulation results
            obs, rew, done, info = gym_env.step(actions)

            episode_rewards += rew

            # Per step print
            if print_per_step_results:
                step += 1
                print(
                    f"step: {step}; agent id: {tracked_agent}; action: {actions[tracked_agent]}; observations: {obs[tracked_agent]}; reward: {rew[tracked_agent]}, done: {done}"
                )
        print(f"Total rewards for episode {episode} is {episode_rewards}")

    gym_env.close(timeout=0)
    print("Closed environment")


@pytest.mark.parametrize("agentType", AGENT_TYPE_PARAMETERS)
def test_pettingzoo(agentType):

    unity_env = initialize_unity_environment(agentType)

    env = HivexParallelEnvWrapper(unity_env=unity_env)

    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=100)

    # TODO: add save model etc. https://github.com/deepmind/meltingpot/blob/main/examples/pettingzoo/sb3_train.py

    unity_env.close()
    print("Closed environment")


@pytest.mark.parametrize("agentType", [])
def test_stable_baselines3(agentType):
    # dm_env_test.check_unity_dm_environment()
    unity_env = initialize_unity_environment(agentType)

    env = HivexVecEnvWrapper(unity_env=unity_env)

    model = PPO(policy="MlpPolicy", env=env, verbose=1, n_steps=100)
    model.learn(total_timesteps=100)

    env.close()
    print("Closed environment")


@pytest.mark.parametrize("agentType", [])
def test_ml_agents(agentType):
    unity_env = initialize_unity_environment(agentType)

    unity_env.reset()

    unity_env.close()
