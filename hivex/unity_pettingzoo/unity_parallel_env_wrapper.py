# Copyright 2022 The HiveX Authors. All Rights Reserved.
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
"""HiveX UnityEnvironment to pettingzoo ParallelEnv wrapper."""

import numpy as np
from typing import Union, Dict, List, Optional, Tuple, TypeVar

from abc import ABC, abstractmethod
from gym import spaces, Space, error

from mlagents_envs.base_env import DecisionSteps, TerminalSteps, ActionTuple
from mlagents_envs import logging_util
from pettingzoo.utils.env import ParallelEnv

from hivex.hivex_wrapper_utils.hivex_wrapper_utils import (
    UnityEnvironment,
    ActionFlattener,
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


class HivexParallelEnvWrapper(ParallelEnv):
    """UnityEnvironment to pettingzoo ParallelEnv wrapper class."""

    # TODO:
    metadata = {"render_modes": ["human"], "name": "rps_v2"}

    def __init__(self, unity_env: UnityEnvironment):
        """Construct a HivexParallelEnvWrapper environment.

        The Parallel environment steps every live agent at once. If you are unsure if you
        have implemented a ParallelEnv correctly, try running the `parallel_api_test` in
        the Developer documentation on the website.

        Attributes:
            unity_env (UnityEnvironment): Unity environment.
        """

        self.env = unity_env
        """Unity environment."""

        self.env.step()
        """Step the environment once to get specs."""

        # Get name of behavior and environment specs
        self.behavior_name = list(self.env.behavior_specs.keys())[0]
        """Behavior name."""

        self.group_spec = self.env.behavior_specs[self.behavior_name]
        """Environment specs."""

        # Check for number of agents in scene.
        decision_steps, _ = self.env.get_steps(self.behavior_name)
        """Next non-terminal step(s)."""

        self.num_players = len(decision_steps.agent_id)
        """Number of agent(s)."""

        self.possible_agents = [
            PLAYER_STR_FORMAT.format(index=index) for index in range(self.num_players)
        ]
        """Available agent(s)."""
        self.agents = self.possible_agents
        """All agent(s)."""

        # --- Set action space of a single Agent ---
        # Set continous action space
        continous_action_range_min = []
        continous_action_range_max = []
        self.continous_action_count = 0
        if self.action_is_continuous():
            self.continous_action_count = self.group_spec.action_spec.continuous_size
            continous_action_range_min = [-1] * self.continous_action_count
            continous_action_range_max = [1] * self.continous_action_count
            """Continous actions."""

        # Set discrete action space
        discrete_action_range_min = []
        discrete_action_range_max = []
        self.discrete_action_count = 0
        if self.action_is_discrete():
            self.discrete_action_count = len(
                self.group_spec.action_spec.discrete_branches
            )
            discrete_action_range_min = [0] * self.discrete_action_count
            discrete_action_range_max = [
                action_size
                for action_size in self.group_spec.action_spec.discrete_branches
            ]
            """Discrete actions."""

        self.single_action_space = []
        self.single_action_space = spaces.Box(
            low=np.array(continous_action_range_min + discrete_action_range_min),
            high=np.array(continous_action_range_max + discrete_action_range_max),
        )

        self.action_spaces = {
            self.possible_agents[i]: self.single_action_space
            for i in range(self.num_players)
        }

        # --- Set observations space of a single Agent ---
        # get all visual observations
        visual_obs_range_min = []
        visual_obs_range_max = []
        if self.get_vis_obs_count() > 0:
            shapes = self.get_vis_obs_shape()
            for shape in shapes:
                visual_obs_range_min = [0] * shape[0] * shape[1]
                visual_obs_range_max = [1] * shape[0] * shape[1]
                pass
        """Visual observations."""

        vec_obs_range_min = []
        vec_obs_range_max = []
        if self.get_vec_obs_size() > 0:
            # for vector observation
            vec_obs_range_min = [np.inf] * self.get_vec_obs_size()
            vec_obs_range_max = [-np.inf] * self.get_vec_obs_size()
        """Vector observations."""

        self.single_observation_space = spaces.Box(
            low=np.array(visual_obs_range_min + vec_obs_range_min),
            high=np.array(visual_obs_range_max + vec_obs_range_max),
            dtype=np.float32,
        )

        self.observation_spaces = {
            self.possible_agents[i]: self.single_observation_space
            for i in range(self.num_players)
        }

    # reset(seed: Optional[int] = None, return_info: bool = False, options: Optional[dict] = None) → Dict[str, ObsType]

    def reset(
        self,
        seed: Optional[int] = None,
        return_info: bool = False,
        options: Optional[dict] = None,
    ) -> ObsDict:
        """
        Resets the environment and returns a dictionary of observations (keyed by the agent name)

        Args:
            seed (int): Seed for the environment.
        Returns:
            observation dictionary (ObsDict): A dictionary of all agent(s)' observations.
        """
        # Reset unity environment
        self.env.reset()

        # ObsDict = Dict[AgentID, ObsType]
        decision_steps, _ = self.env.get_steps(self.behavior_name)

        observations = {}
        for index, observation in enumerate(decision_steps.obs[0]):
            observations[PLAYER_STR_FORMAT.format(index=index)] = observation

        return observations

    def step(
        self, actions: ActionDict
    ) -> Tuple[ObsDict, Dict[str, float], Dict[str, bool], Dict[str, dict]]:
        """

        Args:
            actions (ActionDict): A dictionary of actions keyed by the agent name.
        Returns:
            observation dictionary (ObsDict): Observation dictionary.
            reward dictionary (Dict[str, float]): Reward dictionary.
            done dictionary (Dict[str, bool]): Done dictionary.
            info dictionary (Dict[str, dict]): Info dicitonary.
        """

        # Return new state(s)
        decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)

        # Observations
        observations = {}
        for index, observation in enumerate(decision_steps.obs[0]):
            observations[PLAYER_STR_FORMAT.format(index=index)] = observation

        # Rewards
        rewards = {}
        for index, reward in enumerate(decision_steps.reward):
            rewards[PLAYER_STR_FORMAT.format(index=index)] = reward

        # Dones
        dones = {}
        if len(terminal_steps.interrupted) != 0:
            for index, done in enumerate(terminal_steps.interrupted):

                dones[PLAYER_STR_FORMAT.format(index=index)] = done
        else:
            for index, done in enumerate(self.possible_agents):

                dones[PLAYER_STR_FORMAT.format(index=index)] = False

        # Infos
        infos = {}
        if len(terminal_steps.interrupted) != 0:
            for index, info in enumerate(terminal_steps):
                infos[PLAYER_STR_FORMAT.format(index=index)] = info
        else:
            for index, info in enumerate(decision_steps):
                infos[PLAYER_STR_FORMAT.format(index=index)] = info

        # Construct actions
        action_tuple = ActionTuple()

        if self.action_is_continuous():
            continous_actions = np.array(
                [actions[agent][: self.continous_action_count] for agent in actions]
            )
            action_tuple.add_continuous(continous_actions)
        if self.action_is_discrete():
            discrete_action = np.array(
                [actions[agent][self.continous_action_count :] for agent in actions]
            )
            action_tuple.add_discrete(discrete_action)

        # Set action(s)
        if len(self.env._env_state[self.behavior_name][0]) != 0:
            self.env.set_actions(self.behavior_name, action_tuple)

        # Step environment with new action(s)
        self.env.step()

        # Returns the
        # observation dictionary,
        # reward dictionary,
        # terminated dictionary,
        # truncated dictionary and
        # info dictionary,
        # where each dictionary is keyed by the agent.

        truncated = {}

        return (observations, rewards, dones, truncated, infos)

    def render(self, mode="human") -> None:
        """Displays a rendered frame from the environment. Not used."""
        pass
        raise NotImplementedError

    def close(self):
        """Closes the environment."""
        # Close the Unity environment
        self.env.close()

    def state(self) -> np.ndarray:
        """
        State returns a global view of the environment appropriate for
        centralized training decentralized execution methods like QMIX
        """
        raise NotImplementedError(
            "state() method has not been implemented in the environment {}.".format(
                self.metadata.get("name", self.__class__.__name__)
            )
        )

    def observation_space(self, agent: AgentID = "player_0") -> Space:
        """
        Takes in agent and returns the observation space for that agent.
        MUST return the same value for the same agent name
        Default implementation is to return the observation_spaces dict

        Args:
            agent (AgentID): Agent id.
        Returns:
            observation space specs (gym.Space): Returns the observation space specs per agent id.
        """
        return self.observation_spaces[agent]
        # return self.observation_spaces

    def action_space(self, agent: AgentID) -> Space:
        """
        Takes in agent and returns the action space for that agent.
        MUST return the same value for the same agent name
        Default implementation is to return the action_spaces dict

        Args:
            agent (AgentID): Agent id.
        Returns:
            action space specs (gym.Space): Returns the action space specs per agent id.
        """
        # warnings.warn("Your environment should override the action_space function. Attempting to use the action_spaces dict attribute.")
        return self.action_spaces[agent]

    @property
    def num_agents(self) -> int:
        """
        Returns number of agent(s).

        Returns:
            num_agents (int): Number of agent(s).
        """
        return len(self.agents)

    @property
    def max_num_agents(self) -> int:
        """
        Returns maximum number of agent(s).

        Returns:
            num_agents (int): Maximum number of agent(s).
        """
        return len(self.possible_agents)

    def __str__(self) -> str:
        """
        Returns a name which looks like: "space_invaders_v1" by default

        Returns:
            name (str): Name of environment.
        """
        if hasattr(self, "metadata"):
            return self.metadata.get("name", self.__class__.__name__)
        else:
            return self.__class__.__name__

    @property
    def unwrapped(self) -> ParallelEnv:
        return self

    def _get_vis_obs_list(
        self, step_result: Union[DecisionSteps, TerminalSteps]
    ) -> List[np.ndarray]:
        """Get visual observation list.

        Args:
            step_result (DecisionSteps/TerminalSteps): Decision or terminal step tuple (observation, reward, done, info).
        Returns:
            list of visual observations (list(np.ndarray)): List of visual observation in the form of `List(np.ndarray)`.
        """
        result: List[np.ndarray] = []
        for obs in step_result.obs:
            if len(obs.shape) == 4:
                result.append(obs)
        return result

    def _get_vector_obs(
        self, step_result: Union[DecisionSteps, TerminalSteps]
    ) -> np.ndarray:
        """Get vector observation.

        Args:
            step_result (DecisionSteps/TerminalSteps): Decision or terminal step tuple (observation, reward, done, info).
        Returns:
            vector observations (np.ndarray): Vector observation in the form of `np.ndarray`.
        """
        result: List[np.ndarray] = []
        for obs in step_result.obs:
            if len(obs.shape) == 2:
                result.append(obs)
        return np.concatenate(result, axis=1)

    def get_vec_obs_size(self) -> int:
        """Get vector observation size.

        Returns:
            vector observations size (int): Vector observation size in the form of `int`.
        """
        result = 0
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 1:
                result += obs_spec.shape[0]
        return result

    def get_vis_obs_shape(self) -> List[Tuple]:
        """Get the shape of the visual observation.

        Returns:
            visual observation shape (list(tuple)): Visual observation shape as a `List(Tuple)`.
        """
        result: List[Tuple] = []
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 3:
                result.append(obs_spec.shape)
        return result

    def get_vec_obs_size(self) -> int:
        """Get vector observation size.

        Returns:
            vector observations size (int): Vector observation size in the form of `int`.
        """
        result = 0
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 1:
                result += obs_spec.shape[0]
        return result

    def action_is_continuous(self):
        """Check if environment includes continous actions."""
        return self.group_spec.action_spec.continuous_size > 0

    def action_is_discrete(self):
        """Check if environment includes discrete actions."""
        return self.group_spec.action_spec.discrete_size > 0

    def get_vis_obs_count(self) -> int:
        """Get the number of visual observations.

        Returns:
            visual observation count (int): Visual observation count value as `int`.
        """
        result = 0
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 3:
                result += 1
        return result


# class _ActionTupleBase(ABC):
#     """
#     An object whose fields correspond to action data of continuous and discrete
#     spaces. Dimensions are of (n_agents, continuous_size) and (n_agents, discrete_size),
#     respectively. Note, this also holds when continuous or discrete size is
#     zero.
#     """

#     def __init__(
#         self,
#         continuous: Optional[np.ndarray] = None,
#         discrete: Optional[np.ndarray] = None,
#     ):
#         """Construct an _ActionTupleBase.

#         Attributes:
#             continuous (np.ndarray): Continous action(s).
#             discrete (np.ndarray): Discrete action(s).
#         """
#         self._continuous: Optional[np.ndarray] = None
#         """Continuous actions."""
#         self._discrete: Optional[np.ndarray] = None
#         """Discrete actions."""
#         if continuous is not None:
#             self.add_continuous(continuous)
#         if discrete is not None:
#             self.add_discrete(discrete)

#     @property
#     def continuous(self) -> np.ndarray:
#         """Continuous action(s).

#         Returns:
#             continuous (np.ndarray): Continous action(s).
#         """
#         return self._continuous

#     @property
#     def discrete(self) -> np.ndarray:
#         """Discrete action(s).

#         Returns:
#             discrete (np.ndarray): Discrete action(s).
#         """
#         return self._discrete

#     def add_continuous(self, continuous: np.ndarray) -> None:
#         """Add continous actions.

#         Args:
#             continuous (np.ndarray): Continous action(s) to be added.
#         """
#         if continuous.dtype != np.float32:
#             continuous = continuous.astype(np.float32, copy=False)
#         if self._discrete is None:
#             self._discrete = np.zeros(
#                 (continuous.shape[0], 0), dtype=self.discrete_dtype
#             )
#         self._continuous = continuous

#     def add_discrete(self, discrete: np.ndarray) -> None:
#         """Add discrete action(s).

#         Args:
#             discrete (np.ndarray): Discrete action(s) to be added.
#         """
#         if discrete.dtype != self.discrete_dtype:
#             discrete = discrete.astype(self.discrete_dtype, copy=False)
#         if self._continuous is None:
#             self._continuous = np.zeros((discrete.shape[0], 0), dtype=np.float32)
#         self._discrete = discrete

#     @property
#     @abstractmethod
#     def discrete_dtype(self) -> np.dtype:
#         """Discrete action(s) dtype.

#         Returns:
#             discrete_dtype (np.dtype): Returns the discrete action(s) dtype.
#         """
#         pass


# class ActionTuple(_ActionTupleBase):
#     """
#     An object whose fields correspond to actions of different types.
#     Continuous and discrete actions are numpy arrays of type float32 and
#     int32, respectively and are type checked on construction.
#     Dimensions are of (n_agents, continuous_size) and (n_agents, discrete_size),
#     respectively. Note, this also holds when continuous or discrete size is
#     zero.
#     """

#     @property
#     def discrete_dtype(self) -> np.dtype:
#         """
#         The dtype of a discrete action.

#         Returns:
#             discrete_dtype (np.dtype): The dtype of a discrete action.
#         """
#         return np.int32
