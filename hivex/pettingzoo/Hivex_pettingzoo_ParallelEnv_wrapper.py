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

from utils.Hivex_wrapper_utils import UnityEnvironment, ActionFlattener
from pettingzoo.utils.env import ParallelEnv

from abc import ABC, abstractmethod

from typing import Dict, List, Optional, Tuple, TypeVar
from gym import spaces, error
import gym

import numpy as np
from typing import Union

from mlagents_envs.base_env import DecisionSteps, TerminalSteps, ActionTuple
from mlagents_envs import logging_util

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


class HivexUnityGymException(error.Error):
    """
    Any error related to the gym wrapper of ml-agents.
    """

    pass


class HivexParallelEnvWrapper(ParallelEnv):
    """UnityEnvironment to pettingzoo ParallelEnv wrapper class."""

    def __init__(self, unity_env: UnityEnvironment):
        """Construct a HivexParallelEnvWrapper environment.

        The Parallel environment steps every live agent at once. If you are unsure if you
        have implemented a ParallelEnv correctly, try running the `parallel_api_test` in
        the Developer documentation on the website.

        Attributes:
            unity_env (UnityEnvironment): Unity environment.
        """
        self._env = unity_env
        """Unity environment."""
        self._env.reset()

        self.name = list(self._env.behavior_specs.keys())[0]
        """Behavior name."""

        self.group_spec = self._env.behavior_specs[self.name]
        """Environment specs."""
        self.continuous_size = self.group_spec.action_spec.continuous_size
        """Continous action space size."""
        self.discrete_size = self.group_spec.action_spec.discrete_size
        """Discrete action space size."""
        self.discrete_branches = self.group_spec.action_spec.discrete_branches
        """Discrete action branches."""

        decision_steps, _ = self._env.get_steps(self.name)
        self._num_players = len(decision_steps.agent_id)
        """Number of agent(s)."""
        self.possible_agents = [
            PLAYER_STR_FORMAT.format(index=index) for index in range(self._num_players)
        ]
        """Available agent(s)."""
        self.agents = self.possible_agents
        """All agent(s)."""

        flatten_branched = True

        # Set action spaces
        # Set discrete action space
        if self.group_spec.action_spec.is_discrete():
            self.action_size = self.group_spec.action_spec.discrete_size
            """Discrete action space size."""
            branches = self.group_spec.action_spec.discrete_branches
            if self.group_spec.action_spec.discrete_size == 1:
                self.action_spaces = {
                    self.possible_agents[i]: spaces.Discrete(branches[0])
                    for i in range(self._num_players)
                }
                """Action space(s)."""
            else:
                if flatten_branched:
                    self._flattener = ActionFlattener(branches)
                    """Action branch flattener."""
                    self.action_spaces = {
                        self.possible_agents[i]: self._flattener.action_space
                        for i in range(self._num_players)
                    }
                    """Flattened action space(s)."""
                else:
                    self.action_spaces = {
                        self.possible_agents[i]: spaces.MultiDiscrete(branches)
                        for i in range(self._num_players)
                    }
                    """Branched action space(s)."""

        # Set continous action space
        # TODO test with continous actions
        elif self.group_spec.action_spec.is_continuous():
            if flatten_branched:
                logger.warning(
                    "The environment has a non-discrete action space. It will "
                    "not be flattened."
                )

            self.action_size = self.group_spec.action_spec.continuous_size
            """Total action space size."""
            high = np.array([1] * self.group_spec.action_spec.continuous_size)
            self.action_spaces = spaces.Box(0.0, high, dtype=np.float32)
            """Action space."""
        else:
            raise HivexUnityGymException(
                "The gym wrapper does not provide explicit support for both discrete "
                "and continuous actions."
            )

        # TODO
        uint8_visual = False
        self._allow_multiple_obs = False
        """Allow multiple observations."""

        # Set observations space
        list_spaces: List[gym.Space] = []
        shapes = self._get_vis_obs_shape()
        for shape in shapes:
            if uint8_visual:
                list_spaces.append(spaces.Box(0, 255, dtype=np.uint8, shape=shape))
            else:
                list_spaces.append(spaces.Box(0, 1, dtype=np.float32, shape=shape))
        if self._get_vec_obs_size() > 0:
            # vector observation is last
            high = np.array([np.inf] * self._get_vec_obs_size())
            list_spaces = {
                self.possible_agents[i]: spaces.Box(-high, high, dtype=np.float32)
                for i in range(self._num_players)
            }
        if self._allow_multiple_obs:
            self.observation_spaces = {
                self.possible_agents[i]: spaces.Tuple(list_spaces)
                for i in range(self._num_players)
            }
            """Multi-Observation space."""
        else:
            self.observation_spaces = list_spaces
            """Single-Observation space."""

    def reset(
        self,
        seed: Optional[int] = 0,
    ) -> ObsDict:
        """
        Resets the environment and returns a dictionary of observations (keyed by the agent name)

        Args:
            seed (int): Seed for the environment.
        Returns:
            observation dictionary (ObsDict): A dictionary of all agent(s)' observations.
        """
        # Reset unity environment
        self._env.reset()

        # ObsDict = Dict[AgentID, ObsType]
        decision_steps, _ = self._env.get_steps(self.name)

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
        decision_steps, terminal_steps = self._env.get_steps(self.behavior_name)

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
        _continuous = np.random.uniform(
            low=-1.0, high=1.0, size=(self.num_agents, self.continuous_size)
        )
        _discrete = np.zeros((self.num_agents, self.discrete_size), dtype=np.int32)

        if self.discrete_size > 0:
            _discrete = np.array([[actions[agent]] for agent in self.possible_agents])

        actions = ActionTuple(continuous=_continuous, discrete=_discrete)

        # Step environment with new action(s)
        self._env.set_actions(self.name, actions)
        self._env.step()

        return (observations, rewards, dones, infos)

    def render(self, mode="human") -> None:
        """Displays a rendered frame from the environment. Not used."""
        pass
        raise NotImplementedError

    def close(self):
        """Closes the environment."""
        # Close the Unity environment
        self._env.close()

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

    def observation_space(self, agent: AgentID) -> gym.Space:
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

    def action_space(self, agent: AgentID) -> gym.Space:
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

    def _get_vec_obs_size(self) -> int:
        """Get vector observation size.

        Returns:
            vector observations size (int): Vector observation size in the form of `int`.
        """
        result = 0
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 1:
                result += obs_spec.shape[0]
        return result

    def _get_vis_obs_shape(self) -> List[Tuple]:
        """Get the shape of the visual observation.

        Returns:
            visual observation shape (list(tuple)): Visual observation shape as a `List(Tuple)`.
        """
        result: List[Tuple] = []
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 3:
                result.append(obs_spec.shape)
        return result


class _ActionTupleBase(ABC):
    """
    An object whose fields correspond to action data of continuous and discrete
    spaces. Dimensions are of (n_agents, continuous_size) and (n_agents, discrete_size),
    respectively. Note, this also holds when continuous or discrete size is
    zero.
    """

    def __init__(
        self,
        continuous: Optional[np.ndarray] = None,
        discrete: Optional[np.ndarray] = None,
    ):
        """Construct an _ActionTupleBase.

        Attributes:
            continuous (np.ndarray): Continous action(s).
            discrete (np.ndarray): Discrete action(s).
        """
        self._continuous: Optional[np.ndarray] = None
        """Continuous actions."""
        self._discrete: Optional[np.ndarray] = None
        """Discrete actions."""
        if continuous is not None:
            self.add_continuous(continuous)
        if discrete is not None:
            self.add_discrete(discrete)

    @property
    def continuous(self) -> np.ndarray:
        """Continuous action(s).

        Returns:
            continuous (np.ndarray): Continous action(s).
        """
        return self._continuous

    @property
    def discrete(self) -> np.ndarray:
        """Discrete action(s).

        Returns:
            discrete (np.ndarray): Discrete action(s).
        """
        return self._discrete

    def add_continuous(self, continuous: np.ndarray) -> None:
        """Add continous actions.

        Args:
            continuous (np.ndarray): Continous action(s) to be added.
        """
        if continuous.dtype != np.float32:
            continuous = continuous.astype(np.float32, copy=False)
        if self._discrete is None:
            self._discrete = np.zeros(
                (continuous.shape[0], 0), dtype=self.discrete_dtype
            )
        self._continuous = continuous

    def add_discrete(self, discrete: np.ndarray) -> None:
        """Add discrete action(s).

        Args:
            discrete (np.ndarray): Discrete action(s) to be added.
        """
        if discrete.dtype != self.discrete_dtype:
            discrete = discrete.astype(self.discrete_dtype, copy=False)
        if self._continuous is None:
            self._continuous = np.zeros((discrete.shape[0], 0), dtype=np.float32)
        self._discrete = discrete

    @property
    @abstractmethod
    def discrete_dtype(self) -> np.dtype:
        """Discrete action(s) dtype.

        Returns:
            discrete_dtype (np.dtype): Returns the discrete action(s) dtype.
        """
        pass


class ActionTuple(_ActionTupleBase):
    """
    An object whose fields correspond to actions of different types.
    Continuous and discrete actions are numpy arrays of type float32 and
    int32, respectively and are type checked on construction.
    Dimensions are of (n_agents, continuous_size) and (n_agents, discrete_size),
    respectively. Note, this also holds when continuous or discrete size is
    zero.
    """

    @property
    def discrete_dtype(self) -> np.dtype:
        """
        The dtype of a discrete action.

        Returns:
            discrete_dtype (np.dtype): The dtype of a discrete action.
        """
        return np.int32
