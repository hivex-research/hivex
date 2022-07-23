"""Tests for dm_env.examples.catch."""

from absl.testing import absltest
from dm_env import test_utils
from src.hivex.python.dm_env import *

# from src.hivex.python.Hivex_wrapper_utilities import *
from mlagents_envs.environment import UnityEnvironment
from src.hivex.python.dm_env import Hivex_dm_env_wrapper


unity_env = UnityEnvironment(
    "./src/hivex/environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe",
    no_graphics=True,
)


# TODO: ADJUST EVERYTHING! THIS IS JUST COPY PASTE!
class HivexTest(test_utils.EnvironmentTestMixin, absltest.TestCase):
    def make_object_under_test(self):
        return Hivex_dm_env_wrapper.HivexDmEnvWrapper(env=unity_env)


if __name__ == "__main__":
    absltest.main()
