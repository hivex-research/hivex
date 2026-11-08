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
and adds the transforms the MARL algorithms need: the camera image as its own uint8
``pixels`` tensor when an experiment observes through cameras (``SplitPixels``),
episode-reward tracking and, for centralized value/mixer methods, a global ``state``
built from the agents' vector observations.
"""

from typing import Dict, Optional, Sequence

import numpy as np
import torch
from mlagents_envs.side_channel.engine_configuration_channel import (
    EngineConfigurationChannel,
)
from mlagents_envs.side_channel.environment_parameters_channel import (
    EnvironmentParametersChannel,
)
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents_envs.environment import UnityEnvironment

from torchrl.data import Bounded, Unbounded
from torchrl.envs import Compose, PettingZooWrapper, RewardSum, TransformedEnv
from torchrl.envs.transforms import Transform

from hivex.environments import needs_graphics
from hivex.training.baseline.torchrl import GROUP

# Engine settings for a player that renders (camera experiments), sent over the engine
# configuration channel like the ML-Agents trainer does: a small display and a fixed capture
# rate; the quality level decides what the player keeps in memory (an AerialWildfireSuppression
# player takes 3-5 GB at its built-in quality, about 0.7 GB at level 0, see README). The time
# scale stays with the player's ``time_scale`` environment parameter.
GRAPHICS_ENGINE_CONFIG = dict(width=84, height=84, quality_level=5, target_frame_rate=-1, capture_frame_rate=60)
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


class SplitPixels(Transform):
    """Split the wrapper's flat observation into the camera image(s) and the vector.

    ``HivexParallelEnvWrapper`` concatenates the visual observations (flattened, float32 in
    [0, 1], ``(H, W, C)`` each) in front of the vector observation. This transform keeps the
    vector under ``(group, "observation")`` and writes the image as ``(group, "pixels")``,
    uint8 in ``(n_agents, C, H, W)``: a quarter of the float32 memory in the collector and the
    replay buffer, and the layout the convolutional encoder expects
    (``algorithms.common.PixelEncoder``). Several cameras of one agent must share height and
    width; they are stacked along the channels (DroneBasedReforestation's two 32x32 RGB views
    become 6 channels).
    """

    def __init__(self, vis_shapes: Sequence[Sequence[int]], vec_size: int, group: str = GROUP):
        self.group = group
        self.vis_shapes = [tuple(int(s) for s in shape) for shape in vis_shapes]
        if not self.vis_shapes:
            raise ValueError("no camera observation")
        # ML-Agents 4 sends camera images channel-first, (C, H, W); older players sent (H, W, C).
        # A HIVEX camera has 1, 3 or 4 channels and at least 16 pixels a side.
        self.channel_first = [shape[0] <= 4 < shape[-1] for shape in self.vis_shapes]
        chw = [shape if first else (shape[2], shape[0], shape[1])
               for shape, first in zip(self.vis_shapes, self.channel_first)]
        if len({shape[1:] for shape in chw}) != 1:
            raise NotImplementedError(f"cameras of different sizes: {self.vis_shapes}")
        self.height, self.width = chw[0][1:]
        self.channels = sum(shape[0] for shape in chw)
        self.vis_sizes = [int(np.prod(shape)) for shape in self.vis_shapes]
        self.vec_size = int(vec_size)
        super().__init__(
            in_keys=[(group, "observation")], out_keys=[(group, "observation"), (group, "pixels")]
        )

    def _call(self, tensordict):
        flat = tensordict.get((self.group, "observation"))
        images, start = [], 0
        for shape, size, first in zip(self.vis_shapes, self.vis_sizes, self.channel_first):
            image = flat[..., start : start + size].reshape(*flat.shape[:-1], *shape)
            images.append(image if first else image.movedim(-1, -3))  # (..., C, H, W)
            start += size
        pixels = (torch.cat(images, dim=-3).clamp(0, 1) * 255).round().to(torch.uint8)
        tensordict.set((self.group, "pixels"), pixels)
        tensordict.set((self.group, "observation"), flat[..., start:])
        return tensordict

    forward = _call

    def _reset(self, tensordict, tensordict_reset):
        return self._call(tensordict_reset)

    def transform_observation_spec(self, observation_spec):
        spec = observation_spec[self.group, "observation"]
        observation_spec[self.group, "observation"] = Unbounded(
            shape=(*spec.shape[:-1], self.vec_size), device=spec.device, dtype=spec.dtype
        )
        observation_spec[self.group, "pixels"] = Bounded(
            low=0,
            high=255,
            shape=(*spec.shape[:-1], self.channels, self.height, self.width),
            dtype=torch.uint8,
            device=spec.device,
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
    if not no_graphics:
        engine_channel.set_configuration_parameters(**GRAPHICS_ENGINE_CONFIG)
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

    transforms = []
    # Camera experiments (``visual_observations`` not 0 on a camera environment) get the image
    # as its own uint8 tensor for the convolutional encoder. Otherwise the flat observation is
    # left as the wrapper builds it, so vector-only experiments keep the policies they had.
    if pz_env.vis_obs_shapes and needs_graphics(env_path, env_parameters):
        transforms.append(SplitPixels(pz_env.vis_obs_shapes, pz_env.vec_obs_size, group=group))
    if add_state:
        transforms.append(AgentObsToState(group=group))
    transforms.append(
        RewardSum(
            in_keys=[(group, "reward")],
            out_keys=[(group, "episode_reward")],
        )
    )

    return TransformedEnv(env, Compose(*transforms))
