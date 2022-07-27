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
"""HiveX UnityEnvironment to baselines3 VecEnv wrapper."""

from typing import Any, Tuple, Dict, Optional, List, Union, Iterable, Type
import logging
import itertools
import numpy as np

import gym
from gym import error, spaces
from stable_baselines3.common.vec_env import VecEnv

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.base_env import DecisionSteps, TerminalSteps

# Define type aliases here to avoid circular import
# Used when we want to access one or more VecEnv
VecEnvIndices = Union[None, int, Iterable[int]]
# VecEnvObs is what is returned by the reset() method
# it contains the observation for each env
VecEnvObs = Union[np.ndarray, Dict[str, np.ndarray], Tuple[np.ndarray, ...]]
# VecEnvStepReturn is what is returned by the step() method
# it contains the observation, reward, done, info for each env
VecEnvStepReturn = Tuple[VecEnvObs, np.ndarray, np.ndarray, List[Dict]]


class HivexException(error.Error):
    """
    Any error related to the gym wrapper of ml-agents.
    """

    pass


class HivexVecEnvWrapper(VecEnv):
    """ """

    def __init__(
        self,
        env: UnityEnvironment,
        train_mode: bool = True,
        seed: Optional[int] = 0,
        environment_port: Optional[int] = None,
    ):
        print("init env")
        self.counter = 0
        self.train_mode = train_mode
        self.allow_multiple_obs = True
        self.flattener = None
        self.visual_obs = None

        self.env = env
        self.env.reset()
        self.name = list(self.env.behavior_specs.keys())[0]
        decision_steps, _ = self.env.get_steps(self.name)
        self.num_envs = len(decision_steps.agent_id)
        self.group_spec = self.env.behavior_specs[self.name]

        self.episode_steps = 0
        self.episode = 0
        self.episode_rewards = np.zeros(self.num_envs)

        # Set discrete action space
        if self.group_spec.action_spec.is_discrete():
            self.discrete_action_branch_count = (
                self.group_spec.action_spec.discrete_size
            )
            self.discrete_action_branches = (
                self.group_spec.action_spec.discrete_branches
            )
            self.flattener = ActionFlattener(self.discrete_action_branches)
            self.action_size = self.group_spec.action_spec.discrete_size
            if self.discrete_action_branch_count == 1:
                self.action_space = spaces.Discrete(self.discrete_action_branches[0])
            else:
                # TODO test multi discrete
                self.action_space = spaces.MultiDiscrete(
                    self.discrete_action_branches[0]
                )
        # Set continous action space
        # TODO test with continous actions
        elif self.group_spec.action_spec.is_continuous():
            self.action_size = self.group_spec.action_spec.continuous_size
            high = np.array([1] * self.group_spec.action_spec.continuous_size)
            self.action_space = spaces.Box(0.0, high, dtype=np.float32)
        else:
            raise HivexException(
                "The wrapper does not provide explicit support for both discrete "
                "and continuous actions."
            )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=self.group_spec.observation_specs[0].shape,
            dtype=np.float32,
        )

        super().__init__(self.num_envs, self.observation_space, self.action_space)

        """
        actions = np.random.randint(self.action_space.n, size=self.num_envs)
        obs, rewards, done = self.step(actions)
        """

        print("init env done")

    def reset(self) -> VecEnvObs:
        """
        Reset all the environments and return an array of
        observations, or a tuple of observation arrays.

        If step_async is still doing work, that work will
        be cancelled and step_wait() should not be called
        until step_async() is invoked again.

        :return: observation
        """

        # VecEnvObs = Union[np.ndarray, Dict[str, np.ndarray], Tuple[np.ndarray, ...]]
        self.env.reset()
        decision_step, _ = self.env.get_steps(behavior_name=self.name)

        self.episode_step = 0
        self.episode = 0
        self.episode_rewards = np.zeros(self.num_envs)

        return decision_step.obs[0]

    def step(self, actions: np.ndarray) -> VecEnvStepReturn:
        """
        Step the environments with the given action

        :param actions: the action
        :return: observation, reward, done, information
        """
        self.step_async(actions)
        return self.step_wait()

    def step_async(self, actions: np.ndarray) -> None:
        """
        Tell all the environments to start taking a step
        with the given actions.
        Call step_wait() to get the results of the step.

        You should not call this if a step_async run is
        already pending.
        """

        """if self.num_envs:
            zero_padded_actions = np.zeros(
                (self.num_envs, actions.shape[1]), dtype=np.float32
            )
            zero_padded_actions[: self.num_envs] = actions
            self.actions = zero_padded_actions
        else:"""
        self.actions = actions

    def step_wait(self) -> VecEnvStepReturn:
        """
        Wait for the step taken with step_async().

        :return: observation, reward, done, information
        """

        # Tuple[VecEnvObs, np.ndarray, np.ndarray, List[Dict]]
        if self.flattener is not None:
            # Translate action into list
            actions = [self.flattener.lookup_action(action) for action in self.actions]

        actions = np.array(actions).reshape((len(actions), self.action_size))

        action_tuple = ActionTuple()
        if self.group_spec.action_spec.is_continuous():
            action_tuple.add_continuous(actions)
        else:
            action_tuple.add_discrete(actions)

        self.env.set_actions(self.name, action_tuple)

        self.env.step()
        decision_step, terminal_step = self.env.get_steps(self.name)

        if len(terminal_step) != 0:
            # The agent is done
            print("terminal", self.counter)
            self.counter += 1
            self.episode += 1
            return self.single_step(terminal_step, terminal_step)
        else:
            # print("decision", self.counter)
            self.counter += 1
            return self.single_step(decision_step, terminal_step)

    def close(self) -> None:
        """
        Clean up the environment's resources.
        """
        self.env.close()
        pass

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> List[Any]:
        """
        Return attribute from vectorized environment.

        :param attr_name: The name of the attribute whose value to return
        :param indices: Indices of envs to get attribute from
        :return: List of values of 'attr_name' in all environments
        """
        pass

    def set_attr(
        self, attr_name: str, value: Any, indices: VecEnvIndices = None
    ) -> None:
        """
        Set attribute inside vectorized environments.

        :param attr_name: The name of attribute to assign new value
        :param value: Value to assign to `attr_name`
        :param indices: Indices of envs to assign value
        :return:
        """
        pass

    def env_method(
        self,
        method_name: str,
        *method_args,
        indices: VecEnvIndices = None,
        **method_kwargs,
    ) -> List[Any]:
        """
        Call instance methods of vectorized environments.

        :param method_name: The name of the environment method to invoke.
        :param indices: Indices of envs whose method to call
        :param method_args: Any positional arguments to provide in the call
        :param method_kwargs: Any keyword arguments to provide in the call
        :return: List of items returned by the environment's method call
        """
        pass

    def env_is_wrapped(
        self, wrapper_class: Type[gym.Wrapper], indices: VecEnvIndices = None
    ) -> List[bool]:
        """
        Check if environments are wrapped with a given wrapper.

        :param method_name: The name of the environment method to invoke.
        :param indices: Indices of envs whose method to call
        :param method_args: Any positional arguments to provide in the call
        :param method_kwargs: Any keyword arguments to provide in the call
        :return: True if the env is wrapped, False otherwise, for each env queried.
        """
        return [True] * self.num_envs

    def seed(self, seed: Optional[int] = None) -> List[Union[None, int]]:
        """
        Sets the random seeds for all environments, based on a given seed.
        Each individual environment will still get its own seed, by incrementing the given seed.

        :param seed: The random seed. May be None for completely random seeding.
        :return: Returns a list containing the seeds for each individual env.
            Note that all list elements may be None, if the env does not return anything when being seeded.
        """
        pass

    def single_step(self, info: Union[DecisionSteps, TerminalSteps], terminal_steps):
        if self.allow_multiple_obs:
            visual_obs = self._get_vis_obs_list(info)
            visual_obs_list = []
            for obs in visual_obs:
                visual_obs_list.append(self._preprocess_single(obs[0]))
            default_observation = visual_obs_list
            if self._get_vec_obs_size() >= 1:
                default_observation.append(self._get_vector_obs(info))
        else:
            if self._get_n_vis_obs() >= 1:
                visual_obs = self._get_vis_obs_list(info)
                default_observation = self._preprocess_single(visual_obs[0][0])
            else:
                default_observation = self._get_vector_obs(info)

        if self._get_n_vis_obs() >= 1:
            visual_obs = self._get_vis_obs_list(info)
            self.visual_obs = self._preprocess_single(visual_obs[0][0])

        # done = isinstance([info], TerminalSteps)

        #
        dones = terminal_steps.interrupted
        # print(dones)

        self.episode_rewards += info.reward
        self.episode_steps += 1

        # print(self.episode_steps)

        if any(dones):
            print(f"Episode: {self.episode}")
            if not all(dones):
                logging.warning(
                    "All agent episodes were supposed to finish simultaneously, but this was not the case."
                    f"{sum(dones)}/{len(dones)} agents done."
                )
            d = [
                dict(episode=dict(r=self.episode_rewards[i], l=self.episode_steps))
                for i in range(self.num_envs)
            ]
            self.reset()
        else:
            d = [dict() for _ in dones]
            dones = np.array([False for _ in range(self.num_envs)])

        return default_observation[0], info.reward, dones, d

    def _preprocess_single(self, single_visual_obs: np.ndarray) -> np.ndarray:
        if self.uint8_visual:
            return (255.0 * single_visual_obs).astype(np.uint8)
        else:
            return single_visual_obs

    def _get_n_vis_obs(self) -> int:
        result = 0
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 3:
                result += 1
        return result

    def _get_vis_obs_shape(self) -> List[Tuple]:
        result: List[Tuple] = []
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 3:
                result.append(obs_spec.shape)
        return result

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


class ActionFlattener:
    """
    Flattens branched discrete action spaces into single-branch discrete action spaces.
    """

    def __init__(self, branched_action_space):
        """
        Initialize the flattener.
        :param branched_action_space: A List containing the sizes of each branch of the action
        space, e.g. [2,3,3] for three branches with size 2, 3, and 3 respectively.
        """
        self._action_shape = branched_action_space
        self.action_lookup = self._create_lookup(self._action_shape)
        self.action_space = spaces.Discrete(len(self.action_lookup))

    @classmethod
    def _create_lookup(self, branched_action_space):
        """
        Creates a Dict that maps discrete actions (scalars) to branched actions (lists).
        Each key in the Dict maps to one unique set of branched actions, and each value
        contains the List of branched actions.
        """
        possible_vals = [range(_num) for _num in branched_action_space]
        all_actions = [list(_action) for _action in itertools.product(*possible_vals)]
        # Dict should be faster than List for large action spaces
        action_lookup = {
            _scalar: _action for (_scalar, _action) in enumerate(all_actions)
        }
        return action_lookup

    def lookup_action(self, action):
        """
        Convert a scalar discrete action into a unique set of branched actions.
        :param: action: A scalar value representing one of the discrete actions.
        :return: The List containing the branched actions.
        """
        return self.action_lookup[action]
