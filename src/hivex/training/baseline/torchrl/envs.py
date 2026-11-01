# Copyright 2022 The HIVEX Authors. All Rights Reserved.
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
"""TorchRL environment factory for HIVEX Unity environments.

Wraps the HIVEX PettingZoo ``ParallelEnv`` in ``torchrl.envs.PettingZooWrapper``
and adds the transforms the MARL algorithms need (episode-reward tracking and,
for centralized value/mixer methods, a global ``state`` built from the agents'
observations).
"""

from typing import Dict, Optional

from mlagents_envs.side_channel.engine_configuration_channel import (
    EngineConfigurationChannel,
)
from mlagents_envs.side_channel.environment_parameters_channel import (
    EnvironmentParametersChannel,
)
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents_envs.environment import UnityEnvironment

from torchrl.data import Unbounded
from torchrl.envs import Compose, PettingZooWrapper, RewardSum, TransformedEnv
from torchrl.envs.transforms import Transform

from hivex.training.baseline.torchrl import GROUP
from hivex.training.framework_wrappers.unity_pettingzoo.unity_parallel_env_wrapper import (
    HivexParallelEnvWrapper,
)


class AgentObsToState(Transform):
    """Write a global ``state`` = concatenation of every agent's observation.

    TorchRL 0.5's ``PettingZooWrapper`` reserves a ``state`` spec but does not
    populate it for parallel environments, so we derive the global state here
    from the grouped ``(group, "observation")`` tensor. Used by QMIX's mixer.
    """

    def __init__(self, group: str = GROUP):
        self.group = group
        super().__init__(in_keys=[(group, "observation")], out_keys=["state"])

    def _call(self, tensordict):
        obs = tensordict.get((self.group, "observation"))
        # (*batch, n_agents, obs_dim) -> (*batch, n_agents * obs_dim)
        tensordict.set("state", obs.flatten(-2, -1))
        return tensordict

    forward = _call

    def _reset(self, tensordict, tensordict_reset):
        return self._call(tensordict_reset)

    def transform_observation_spec(self, observation_spec):
        group_obs_spec = observation_spec[self.group, "observation"]
        n_agents = group_obs_spec.shape[-2]
        obs_dim = group_obs_spec.shape[-1]
        observation_spec["state"] = Unbounded(
            shape=(*observation_spec.shape, n_agents * obs_dim),
            device=observation_spec.device,
        )
        return observation_spec


def make_unity_env(
    env_path: str,
    worker_id: int = 0,
    base_port: int = 5005,
    no_graphics: bool = False,
    seed: int = 0,
    env_parameters: Optional[Dict[str, float]] = None,
) -> HivexParallelEnvWrapper:
    """Create a HIVEX PettingZoo ParallelEnv for a Unity build.

    Args:
        env_path: Path to the Unity executable.
        worker_id: ML-Agents worker id (offsets the port).
        base_port: Base communication port.
        no_graphics: Pass -nographics. It blanks the camera observations, but a player that
            renders in batch mode grows with every frame it draws, so the pipeline passes it
            whenever no camera is observed (``hivex.environments.needs_graphics``).
        seed: Environment seed.
        env_parameters: Task/difficulty parameters set via the side channel
            (e.g. ``{"task": 0, "difficulty": 5}`` or ``{"pattern": 3}``).
    """
    engine_channel = EngineConfigurationChannel()
    params_channel = EnvironmentParametersChannel()
    # the players write their episode statistics to the stats channel; without a receiver
    # mlagents_envs logs an "Unknown side channel" warning on every step
    stats_channel = StatsSideChannel()
    unity_env = UnityEnvironment(
        file_name=env_path,
        worker_id=worker_id,
        base_port=base_port,
        no_graphics=no_graphics,
        seed=seed,
        side_channels=[engine_channel, params_channel, stats_channel],
        # every HIVEX player runs in batch mode: no window; the graphics device only for cameras
        additional_args=["-batchmode"],
    )
    for key, value in (env_parameters or {}).items():
        params_channel.set_float_parameter(key, float(value))

    return HivexParallelEnvWrapper(unity_env=unity_env)


def make_env(
    env_path: str,
    *,
    worker_id: int = 0,
    base_port: int = 5005,
    no_graphics: bool = False,
    seed: int = 0,
    env_parameters: Optional[Dict[str, float]] = None,
    device: str = "cpu",
    add_state: bool = False,
    group: str = GROUP,
) -> TransformedEnv:
    """Create a TorchRL environment for a HIVEX Unity build.

    Args:
        add_state: Append the global ``state`` transform (needed by QMIX).
        group: TorchRL group name that collects the homogeneous HIVEX agents.
    """
    pz_env = make_unity_env(
        env_path=env_path,
        worker_id=worker_id,
        base_port=base_port,
        no_graphics=no_graphics,
        seed=seed,
        env_parameters=env_parameters,
    )

    env = PettingZooWrapper(
        env=pz_env,
        categorical_actions=True,
        use_mask=False,
        group_map={group: list(pz_env.possible_agents)},
        device=device,
        seed=seed,
    )

    transforms = [
        RewardSum(
            in_keys=[(group, "reward")],
            out_keys=[(group, "episode_reward")],
        )
    ]
    if add_state:
        transforms.insert(0, AgentObsToState(group=group))

    return TransformedEnv(env, Compose(*transforms))
