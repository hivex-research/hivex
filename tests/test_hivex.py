import pytest
from pytest import raises
from sys import platform

import hivex
from hivex.dm_env.Hivex_dm_env_wrapper import *
from hivex.dm_env.utilities import dm_env_test
from hivex.utils.Hivex_wrapper_utils import *

FILE_NAME = ""

if platform == "linux" or platform == "linux2":
    # Linux
    FILE_NAME = "./environments/test/hivex_test_env_rolling_ball_headless_win/ML-Rolling-Ball_Unity.exe"
# elif platform == "darwin":
# OS X
# FILE_NAME = "./environments/test/hivex_test_env_rolling_ball_headless_win/ML-Rolling-Ball_Unity.exe"
elif platform == "win32":
    # Windows
    FILE_NAME = "./environments/test/hivex_test_env_rolling_ball_headless_win/ML-Rolling-Ball_Unity.exe"

ID = 0


"""@pytest.mark.parametrize("agent_type", [0, 1, 2, 3, 4])
def test_dm_env():
    dm_env_test.check_unity_dm_environment()
    pass"""


@pytest.mark.parametrize("agent_type", [0, 1, 2, 3, 4])
def test_ml_agents(agent_type):
    global ID
    ID += 1

    channel = EnvironmentParametersChannel()
    channel.set_float_parameter("agent_type", agent_type)
    unity_env = UnityEnvironment(
        file_name=FILE_NAME, worker_id=ID, no_graphics=True, side_channels=[channel]
    )
    unity_env.reset()

    unity_env.close()


"""@pytest.mark.parametrize("agent_type", [0, 1, 2, 3, 4])
def test_gym(agent_type):
    global ID
    ID += 1

    channel = EnvironmentParametersChannel()
    channel.set_float_parameter("agent_type", agent_type)
    unity_env = UnityEnvironment(
        file_name=FILE_NAME, worker_id=ID, no_graphics=True, side_channels=[channel]
    )
    unity_env.reset()

    unity_env.close()"""
