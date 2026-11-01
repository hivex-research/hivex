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
#
"""HIVEX UnityEnvironment to PettingZoo ParallelEnv wrapper (PettingZoo >= 1.24)."""

import numpy as np
from typing import Dict, List, Optional, Tuple, TypeVar

# PettingZoo >= 1.24 uses gymnasium spaces and the 5-tuple parallel step API.
from gymnasium import spaces, Space
from pettingzoo.utils.env import ParallelEnv

# ML-Agents
from mlagents_envs.base_env import ActionTuple
from mlagents_envs import logging_util

# hivex
from hivex.training.framework_wrappers.wrapper_utils import (
    UnityEnvironment,
    action_is_continuous,
    action_is_discrete,
    get_vec_obs_size,
    get_vector_obs,
    get_vis_obs_count,
    get_vis_obs_list,
    get_vis_obs_shape,
)

logger = logging_util.get_logger(__name__)
"""Logger."""

ObsType = TypeVar("ObsType")
"""Observation type."""

ActionType = TypeVar("ActionType")
"""Action type."""

AgentID = str
"""Agent id."""

ObsDict = Dict[AgentID, ObsType]
"""Observation shape."""

ActionDict = Dict[AgentID, ActionType]
"""Action shape."""

PLAYER_STR_FORMAT = "player_{index}"
"""Agent player-id format."""

# Action-space modes.
CONTINUOUS = "continuous"
DISCRETE = "discrete"
HYBRID = "hybrid"


class HivexParallelEnvWrapper(ParallelEnv):
    """UnityEnvironment to PettingZoo ``ParallelEnv`` wrapper.

    Produces flat ``float32`` observations that match the declared observation
    space, gymnasium action spaces (``Box`` for continuous, ``MultiDiscrete``
    for discrete, a ``Box`` fallback for hybrid action spaces), and the
    PettingZoo >= 1.24 API (``reset`` returns ``(obs, infos)`` and ``step``
    returns the 5-tuple ``obs, rewards, terminations, truncations, infos``).
    This is the shape ``torchrl.envs.PettingZooWrapper`` expects.
    """

    metadata = {"render_modes": ["human"], "name": "hivex_parallel"}

    def __init__(self, unity_env: UnityEnvironment):
        """Construct a HivexParallelEnvWrapper environment.

        Attributes:
            unity_env (UnityEnvironment): Unity environment.
        """
        self.env = unity_env
        """Unity environment."""

        self.render_mode = None

        # Step once so the behavior specs become available.
        self.env.step()

        self.behavior_name = list(self.env.behavior_specs.keys())[0]
        """Behavior name."""

        self.group_spec = self.env.behavior_specs[self.behavior_name]
        """Environment specs."""

        # Reset before counting: after a single step not every agent has
        # necessarily reported yet, but after a reset all live agents appear in
        # the decision steps.
        self._episode_ended = False
        self.env.reset()
        decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)
        self.num_players = len(decision_steps) + len(terminal_steps)
        """Number of agent(s)."""

        self.possible_agents = [
            PLAYER_STR_FORMAT.format(index=index) for index in range(self.num_players)
        ]
        """Available agent(s)."""
        self.agents = list(self.possible_agents)
        """Currently live agent(s)."""

        # --- Action space of a single agent ---
        self.continous_action_count = 0
        if action_is_continuous(group_spec=self.group_spec):
            self.continous_action_count = self.group_spec.action_spec.continuous_size

        self.discrete_branches: Tuple[int, ...] = tuple()
        if action_is_discrete(group_spec=self.group_spec):
            self.discrete_branches = tuple(
                self.group_spec.action_spec.discrete_branches
            )

        self.single_action_space, self.action_mode = self._build_action_space()
        self.action_spaces = {
            agent: self.single_action_space for agent in self.possible_agents
        }

        # --- Observation space of a single agent (flat float32 vector) ---
        self.vec_obs_size = get_vec_obs_size(group_spec=self.group_spec)
        self.vis_obs_shapes = (
            get_vis_obs_shape(group_spec=self.group_spec)
            if get_vis_obs_count(self.group_spec) > 0
            else []
        )
        self.vis_obs_size = int(
            sum(int(np.prod(shape)) for shape in self.vis_obs_shapes)
        )
        self.obs_size = self.vec_obs_size + self.vis_obs_size

        self.single_observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_size,), dtype=np.float32
        )
        self.observation_spaces = {
            agent: self.single_observation_space for agent in self.possible_agents
        }

        # --- Global state (concatenated agent observations) ---
        self.state_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.num_players * self.obs_size,),
            dtype=np.float32,
        )

        # Per-agent buffers, keyed by player id.
        self._observations: ObsDict = {
            agent: np.zeros(self.obs_size, dtype=np.float32)
            for agent in self.possible_agents
        }

    # ------------------------------------------------------------------ specs
    def _build_action_space(self) -> Tuple[Space, str]:
        """Build the single-agent action space and its mode."""
        c = self.continous_action_count
        branches = self.discrete_branches

        if c > 0 and len(branches) == 0:
            return (
                spaces.Box(low=-1.0, high=1.0, shape=(c,), dtype=np.float32),
                CONTINUOUS,
            )
        if c == 0 and len(branches) > 0:
            return spaces.MultiDiscrete(np.array(branches, dtype=np.int64)), DISCRETE

        # Hybrid: expose a single Box; discrete branches are rounded in step().
        low = np.array([-1.0] * c + [0.0] * len(branches), dtype=np.float32)
        high = np.array(
            [1.0] * c + [float(b - 1) for b in branches], dtype=np.float32
        )
        return spaces.Box(low=low, high=high, dtype=np.float32), HYBRID

    def observation_space(self, agent: AgentID = "player_0") -> Space:
        """Return the observation space for ``agent``."""
        return self.observation_spaces[agent]

    def action_space(self, agent: AgentID = "player_0") -> Space:
        """Return the action space for ``agent``."""
        return self.action_spaces[agent]

    def state(self) -> np.ndarray:
        """Global state = concatenation of every agent's observation.

        Appropriate for centralized-training / decentralized-execution methods
        such as MAPPO and QMIX.
        """
        return np.concatenate(
            [self._observations[agent] for agent in self.possible_agents]
        ).astype(np.float32)

    # ---------------------------------------------------------------- helpers
    def _flatten_observations(self, step_result) -> None:
        """Fill ``self._observations`` with flat float32 vectors from a step."""
        if len(step_result) == 0:
            return

        vector_obs = get_vector_obs(step_result=step_result)
        visual_obs = get_vis_obs_list(step_result=step_result)

        for index, agent_id in enumerate(step_result.agent_id):
            parts: List[np.ndarray] = []
            for vis in visual_obs:
                parts.append(np.asarray(vis[index], dtype=np.float32).reshape(-1))
            if len(vector_obs) != 0:
                parts.append(np.asarray(vector_obs[index], dtype=np.float32).reshape(-1))
            if parts:
                flat = np.concatenate(parts).astype(np.float32)
                self._observations[PLAYER_STR_FORMAT.format(index=agent_id)] = flat

    def _encode_actions(self, actions: ActionDict, agent_ids) -> ActionTuple:
        """Convert a per-agent action dict into an ML-Agents ``ActionTuple``.

        ML-Agents expects exactly one row per agent currently requesting a
        decision, in ``decision_steps`` order — not one row per possible agent.
        Some environments (e.g. OceanPlasticCollection) only request decisions
        for a subset of their agents on a given tick.
        """
        continuous_rows: List[np.ndarray] = []
        discrete_rows: List[np.ndarray] = []

        for agent_id in agent_ids:
            agent = PLAYER_STR_FORMAT.format(index=agent_id)
            a = np.asarray(actions[agent]).reshape(-1)
            if self.action_mode == CONTINUOUS:
                continuous_rows.append(a.astype(np.float32))
            elif self.action_mode == DISCRETE:
                discrete_rows.append(a.astype(np.int32))
            else:  # HYBRID
                continuous_rows.append(
                    a[: self.continous_action_count].astype(np.float32)
                )
                discrete_rows.append(
                    np.rint(a[self.continous_action_count :]).astype(np.int32)
                )

        action_tuple = ActionTuple()
        if continuous_rows:
            action_tuple.add_continuous(np.stack(continuous_rows))
        if discrete_rows:
            action_tuple.add_discrete(np.stack(discrete_rows))
        return action_tuple

    # ------------------------------------------------------------------- api
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[ObsDict, Dict[str, dict]]:
        """Reset the environment.

        Returns:
            observations (ObsDict): Per-agent observation dictionary.
            infos (Dict[str, dict]): Per-agent info dictionary.
        """
        if self._episode_ended:
            # The agents ended the episode themselves (max step, in lockstep) and the player
            # has already built the next world and requested the first decisions of the new
            # episode. An Academy reset here would interrupt that episode and build the world
            # a second time: twice the generation work per episode and a different world
            # sequence from the ML-Agents trainer, which never resets between episodes.
            decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)
            while len(decision_steps) == 0:
                self.env.step()
                decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)
        else:
            self.env.reset()
            decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)
        self._episode_ended = False
        self.agents = list(self.possible_agents)

        self._flatten_observations(decision_steps)
        if not len(decision_steps):
            self._flatten_observations(terminal_steps)

        infos = {agent: {} for agent in self.possible_agents}
        return dict(self._observations), infos

    def step(
        self, actions: ActionDict
    ) -> Tuple[
        ObsDict,
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, dict],
    ]:
        """Step every live agent at once.

        Args:
            actions (ActionDict): Per-agent action dictionary.
        Returns:
            observations, rewards, terminations, truncations, infos — each a
            dictionary keyed by agent id.
        """
        # Apply actions from the *previous* observation before advancing. Only
        # the agents in the pending decision steps may be assigned an action.
        pending_decision_steps = self.env._env_state[self.behavior_name][0]
        if len(pending_decision_steps) != 0:
            self.env.set_actions(
                self.behavior_name,
                self._encode_actions(actions, pending_decision_steps.agent_id),
            )
        self.env.step()

        decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)
        # every agent finished: the next reset() continues with the world the player built
        self._episode_ended = len(terminal_steps) == len(self.possible_agents)

        # Observations.
        self._flatten_observations(decision_steps)
        self._flatten_observations(terminal_steps)

        # Rewards.
        rewards = {agent: 0.0 for agent in self.possible_agents}
        for index, reward in enumerate(decision_steps.reward):
            rewards[PLAYER_STR_FORMAT.format(index=decision_steps.agent_id[index])] = (
                float(reward)
            )
        for index, reward in enumerate(terminal_steps.reward):
            rewards[PLAYER_STR_FORMAT.format(index=terminal_steps.agent_id[index])] = (
                float(reward)
            )

        # Terminations / truncations. ML-Agents flags interrupted episodes
        # (max-step truncation) via ``terminal_steps.interrupted``.
        terminations = {agent: False for agent in self.possible_agents}
        truncations = {agent: False for agent in self.possible_agents}
        for index, agent_id in enumerate(terminal_steps.agent_id):
            agent = PLAYER_STR_FORMAT.format(index=agent_id)
            interrupted = bool(terminal_steps.interrupted[index])
            truncations[agent] = interrupted
            terminations[agent] = not interrupted

        infos = {agent: {} for agent in self.possible_agents}

        return (
            dict(self._observations),
            rewards,
            terminations,
            truncations,
            infos,
        )

    def render(self):
        """Rendering is not supported for headless Unity builds."""
        raise NotImplementedError

    def close(self):
        """Close the Unity environment."""
        self.env.close()

    @property
    def num_agents(self) -> int:
        """Number of currently live agent(s)."""
        return len(self.agents)

    @property
    def max_num_agents(self) -> int:
        """Maximum number of agent(s)."""
        return len(self.possible_agents)

    def __str__(self) -> str:
        return self.metadata.get("name", self.__class__.__name__)

    @property
    def unwrapped(self) -> ParallelEnv:
        return self
