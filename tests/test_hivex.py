import pytest
from pytest import raises

import hivex
from hivex.dm_env.Hivex_dm_env_wrapper import *
from hivex.dm_env.utilities import dm_env_test

from hivex.utils.Hivex_wrapper_utils import *


def test_dm_env():
    # dm_env_test.check_unity_dm_environment()
    pass


"""
def test_ml_agents():
    unity_env = UnityEnvironment(
        file_name="./environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe",
        no_graphics=True,
        seed=0,
        worker_id=2,
    )

    unity_env.step()

    unity_env._close(timeout=0)
    # unity_env.reset()
    # behavior_name, spec = check_unity_environment(env=unity_env)
"""

from hivex.gym.Hivex_gym_wrapper import *


def test_gym():

    unity_env = UnityEnvironment(
        file_name="./environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe",
        no_graphics=False,
        seed=0,
        worker_id=4,
        # timeout_wait=1,
    )

    unity_env.close()

    """gym_env = HivexGymWrapper(unity_env=unity_env)

    actions = np.array(
        [
            [
                (action_space[0].sample() if action_space[0] is not None else None),
                (action_space[1].sample() if action_space[1] is not None else None),
            ]
            for action_space in gym_env.action_space
        ]
    )"""

    # Get the new simulation results
    # obs, rew, done, info = gym_env.step(actions)

    # gym_env.close()

    # unity_env._process.kill()
    # gym_env.close(timeout=0)
