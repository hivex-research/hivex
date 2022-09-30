import pytest
from pytest import raises
from sys import platform
import random

import hivex
from hivex.dm_env.Hivex_dm_env_wrapper import *
from hivex.dm_env.utilities import dm_env_test

from hivex.gym.Hivex_gym_wrapper import *

from stable_baselines3 import PPO
from hivex.stable_baselines3.Hivex_stable_baselines3_VecEnv_wrapper import (
    HivexVecEnvWrapper,
)

from hivex.pettingzoo.Hivex_pettingzoo_ParallelEnv_wrapper import (
    HivexParallelEnvWrapper,
)

from hivex.utils.Hivex_wrapper_utils import *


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

AGENT_TYPE_PARAMETERS = [0, 1, 2, 3, 4]


def initialize_unity_environment(agentType: int) -> UnityEnvironment:
    global ID

    channel = EnvironmentParametersChannel()
    channel.set_float_parameter("agent_type", agentType)
    unity_env = UnityEnvironment(
        file_name=ENV_PATH, worker_id=ID, no_graphics=True, side_channels=[channel]
    )
    ID += 1
    unity_env.reset()

    return unity_env


@pytest.mark.parametrize("agentType", AGENT_TYPE_PARAMETERS)
def test_dm_env(agentType):
    # dm_env_test.check_unity_dm_environment()
    unity_env = initialize_unity_environment(agentType)

    dm_env_env = HivexDmEnvWrapper(unity_env=unity_env)
    StepType = dm_env._environment.StepType

    action_spec = dm_env_env.action_spec()

    print_per_step_results = False
    for episode in range(2):
        dm_env_env.reset()
        tracked_agent = 0
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step = 0
        while not done:
            # Generate an action for all agents
            actions = np.array(
                [
                    random.randint(action_spec.minimum, action_spec.maximum - 1)
                    for _ in range(dm_env_env.n_agents)
                ]
            )

            # Get the new simulation results
            time_step = dm_env_env.step(action=actions)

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


@pytest.mark.parametrize("agentType", [])  # AGENT_TYPE_PARAMETERS
def test_gym(agentType):
    # dm_env_test.check_unity_dm_environment()
    unity_env = initialize_unity_environment(agentType)

    gym_env = HivexGymWrapper(unity_env=unity_env)

    check_unity_gym_environment(env=gym_env)

    print_per_step_results = False
    for episode in range(2):
        gym_env.reset()
        tracked_agent = 0
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step = 0
        while not done:
            # Generate an action for all agents
            # action_space[0].sample()
            # actions = np.array([gym_env.action_space[i].sample() for i in range(gym_env.n_agents)])

            actions = np.array(
                [
                    [
                        (
                            action_space[0].sample()
                            if action_space[0] is not None
                            else None
                        ),
                        (
                            action_space[1].sample()
                            if action_space[1] is not None
                            else None
                        ),
                    ]
                    for action_space in gym_env.action_space
                ]
            )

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


@pytest.mark.parametrize("agentType", [])
def test_stable_baselines3(agentType):
    # dm_env_test.check_unity_dm_environment()
    unity_env = initialize_unity_environment(agentType)

    env = HivexVecEnvWrapper(unity_env=unity_env)

    model = PPO(policy="MlpPolicy", env=env, verbose=1)
    model.learn(total_timesteps=6000)

    env.close()
    print("Closed environment")


@pytest.mark.parametrize("agentType", [])
def test_ml_agents(agentType):
    unity_env = initialize_unity_environment(agentType)

    unity_env.reset()

    unity_env.close()


@pytest.mark.parametrize("agentType", [])
def test_pettingzoo(agentType):

    unity_env = initialize_unity_environment(agentType)

    env = HivexParallelEnvWrapper(unity_env=unity_env)

    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=6000)

    # TODO: add save model etc. https://github.com/deepmind/meltingpot/blob/main/examples/pettingzoo/sb3_train.py

    unity_env.close()
    print("Closed environment")
