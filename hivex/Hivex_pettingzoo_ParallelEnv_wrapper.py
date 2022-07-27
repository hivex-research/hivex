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
"""HiveX UnityEnvironment to pettingzoo ParallelEnv wrapper."""

from Hivex_wrapper_utilities import *
from pettingzoo.utils.env import ParallelEnv
from mlagents_envs.environment import UnityEnvironment

from abc import ABC, abstractmethod

from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, TypeVar
from gym import spaces
import gym
import numpy as np
from typing import Union

from mlagents_envs.base_env import (
    DecisionSteps,
    TerminalSteps,
    ActionTuple,
)

from mlagents_envs import logging_util

logger = logging_util.get_logger(__name__)

ObsType = TypeVar("ObsType")
ActionType = TypeVar("ActionType")
AgentID = str

ObsDict = Dict[AgentID, ObsType]
ActionDict = Dict[AgentID, ActionType]

PLAYER_STR_FORMAT = "player_{index}"


class HivexParallelEnvWrapper(ParallelEnv):
    """
    The Parallel environment steps every live agent at once. If you are unsure if you
    have implemented a ParallelEnv correctly, try running the `parallel_api_test` in
    the Developer documentation on the website.
    """

    def __init__(self, unity_env: UnityEnvironment, max_cycles: int):
        # self.env_config = config_dict.ConfigDict(env_config)
        self.max_cycles = max_cycles

        self._env = unity_env
        self._env.reset()

        self.name = list(self._env.behavior_specs.keys())[0]

        self.group_spec = self._env.behavior_specs[self.name]
        self.continuous_size = self.group_spec.action_spec.continuous_size
        self.discrete_size = self.group_spec.action_spec.discrete_size
        self.discrete_branches = self.group_spec.action_spec.discrete_branches

        decision_steps, _ = self._env.get_steps(self.name)
        self._num_players = len(decision_steps.agent_id)
        self.possible_agents = [
            PLAYER_STR_FORMAT.format(index=index) for index in range(self._num_players)
        ]
        self.agents = self.possible_agents

        flatten_branched = True

        # Set action spaces
        # Set discrete action space
        if self.group_spec.action_spec.is_discrete():
            self.action_size = self.group_spec.action_spec.discrete_size
            branches = self.group_spec.action_spec.discrete_branches
            if self.group_spec.action_spec.discrete_size == 1:
                self.action_spaces = {
                    self.possible_agents[i]: spaces.Discrete(branches[0])
                    for i in range(self._num_players)
                }
            else:
                if flatten_branched:
                    self._flattener = ActionFlattener(branches)
                    self.action_spaces = {
                        self.possible_agents[i]: self._flattener.action_space
                        for i in range(self._num_players)
                    }
                else:
                    self.action_spaces = {
                        self.possible_agents[i]: spaces.MultiDiscrete(branches)
                        for i in range(self._num_players)
                    }

        # Set continous action space
        # TODO test with continous actions
        elif self.group_spec.action_spec.is_continuous():
            if flatten_branched:
                logger.warning(
                    "The environment has a non-discrete action space. It will "
                    "not be flattened."
                )

            self.action_size = self.group_spec.action_spec.continuous_size
            high = np.array([1] * self.group_spec.action_spec.continuous_size)
            self.action_spaces = spaces.Box(0.0, high, dtype=np.float32)
        else:
            raise HivexUnityGymException(
                "The gym wrapper does not provide explicit support for both discrete "
                "and continuous actions."
            )

        # TODO
        uint8_visual = False
        self._allow_multiple_obs = False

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
        else:
            self.observation_spaces = list_spaces  # only return the first one

        # self.observation_space: Optional[gym.spaces.Space] = None,
        # self.action_space: Optional[gym.spaces.Space] = None,

    def reset(
        self,
        seed: Optional[int] = 0,
        return_info: bool = False,
        options: Optional[dict] = None,
    ) -> ObsDict:
        """
        Resets the environment and returns a dictionary of observations (keyed by the agent name)
        """
        self._env.reset()
        self.behavior_name = list(self._env.behavior_specs)[0]
        # ObsDict = Dict[AgentID, ObsType]
        decision_steps, terminal_steps = self._env.get_steps(self.behavior_name)

        observations = {}
        for index, observation in enumerate(decision_steps.obs[0]):

            observations[PLAYER_STR_FORMAT.format(index=index)] = observation
        return observations

    def step(
        self, actions: ActionDict
    ) -> Tuple[ObsDict, Dict[str, float], Dict[str, bool], Dict[str, dict]]:
        """
        receives a dictionary of actions keyed by the agent name.
        Returns the
        observation dictionary,
        reward dictionary,
        done dictionary,
        and info dictionary,
        where each dictionary is keyed by the agent.
        """

        decision_steps, terminal_steps = self._env.get_steps(self.behavior_name)

        observations = {}
        for index, observation in enumerate(decision_steps.obs[0]):
            observations[PLAYER_STR_FORMAT.format(index=index)] = observation

        rewards = {}
        for index, reward in enumerate(decision_steps.reward):
            rewards[PLAYER_STR_FORMAT.format(index=index)] = reward

        dones = {}
        if len(terminal_steps.interrupted) != 0:
            for index, done in enumerate(terminal_steps.interrupted):

                dones[PLAYER_STR_FORMAT.format(index=index)] = done
        else:
            for index, done in enumerate(self.possible_agents):

                dones[PLAYER_STR_FORMAT.format(index=index)] = False

        infos = {}
        if len(terminal_steps.interrupted) != 0:
            for index, info in enumerate(terminal_steps):
                infos[PLAYER_STR_FORMAT.format(index=index)] = info
        else:
            for index, info in enumerate(decision_steps):
                infos[PLAYER_STR_FORMAT.format(index=index)] = info

        _continuous = np.random.uniform(
            low=-1.0, high=1.0, size=(self.num_agents, self.continuous_size)
        )
        _discrete = np.zeros((self.num_agents, self.discrete_size), dtype=np.int32)

        if self.discrete_size > 0:
            _discrete = np.array([[actions[agent]] for agent in self.possible_agents])

        actions = ActionTuple(continuous=_continuous, discrete=_discrete)

        self._env.set_actions(self.name, actions)

        self._env.step()

        return (observations, rewards, dones, infos)

    def render(self, mode="human") -> None:
        """
        Displays a rendered frame from the environment, if supported.
        Alternate render modes in the default environments are `'rgb_array'`
        which returns a numpy array and is supported by all environments outside
        of classic, and `'ansi'` which returns the strings printed
        (specific to classic environments).
        """
        raise NotImplementedError

    def close(self):
        """
        Closes the rendering window.
        """
        pass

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
        """
        # warnings.warn("Your environment should override the observation_space function. Attempting to use the observation_spaces dict attribute.")
        return self.observation_spaces[agent]

    def action_space(self, agent: AgentID) -> gym.Space:
        """
        Takes in agent and returns the action space for that agent.
        MUST return the same value for the same agent name
        Default implementation is to return the action_spaces dict
        """
        # warnings.warn("Your environment should override the action_space function. Attempting to use the action_spaces dict attribute.")
        return self.action_spaces[agent]

    @property
    def num_agents(self) -> int:
        return len(self.agents)

    @property
    def max_num_agents(self) -> int:
        return len(self.possible_agents)

    def __str__(self) -> str:
        """
        returns a name which looks like: "space_invaders_v1" by default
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
        result: List[np.ndarray] = []
        for obs in step_result.obs:
            if len(obs.shape) == 4:
                result.append(obs)
        return result

    def _get_vector_obs(
        self, step_result: Union[DecisionSteps, TerminalSteps]
    ) -> np.ndarray:
        result: List[np.ndarray] = []
        for obs in step_result.obs:
            if len(obs.shape) == 2:
                result.append(obs)
        return np.concatenate(result, axis=1)

    def _get_vec_obs_size(self) -> int:
        result = 0
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 1:
                result += obs_spec.shape[0]
        return result

    def _get_vis_obs_shape(self) -> List[Tuple]:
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
        self._continuous: Optional[np.ndarray] = None
        self._discrete: Optional[np.ndarray] = None
        if continuous is not None:
            self.add_continuous(continuous)
        if discrete is not None:
            self.add_discrete(discrete)

    @property
    def continuous(self) -> np.ndarray:
        return self._continuous

    @property
    def discrete(self) -> np.ndarray:
        return self._discrete

    def add_continuous(self, continuous: np.ndarray) -> None:
        if continuous.dtype != np.float32:
            continuous = continuous.astype(np.float32, copy=False)
        if self._discrete is None:
            self._discrete = np.zeros(
                (continuous.shape[0], 0), dtype=self.discrete_dtype
            )
        self._continuous = continuous

    def add_discrete(self, discrete: np.ndarray) -> None:
        if discrete.dtype != self.discrete_dtype:
            discrete = discrete.astype(self.discrete_dtype, copy=False)
        if self._continuous is None:
            self._continuous = np.zeros((discrete.shape[0], 0), dtype=np.float32)
        self._discrete = discrete

    @property
    @abstractmethod
    def discrete_dtype(self) -> np.dtype:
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
        """
        return np.int32
