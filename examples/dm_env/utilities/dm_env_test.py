"""Tests for dm_env.examples.catch."""

from absl.testing import absltest
from dm_env import test_utils
from src.hivex.python.dm_env import *

from mlagents_envs.environment import UnityEnvironment
from src.hivex.python.dm_env.Hivex_dm_env_wrapper import *

unity_env = UnityEnvironment(
    "./src/hivex/environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe",
    no_graphics=True,
)


class HivexTest(test_utils.EnvironmentTestMixin, absltest.TestCase):
    def make_object_under_test(self):
        return HivexDmEnvWrapper(env=unity_env)


def check_unity_dm_environment():
    absltest.main()


if __name__ == "__main__":
    check_unity_dm_environment()
