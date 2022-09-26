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
# Based on the dm_env repository catch example.
# Docstrings have been copied for ease of development.
# https://github.com/deepmind/dm_env/blob/master/examples/catch.py
# https://github.com/deepmind/dm_env/blob/master/dm_env/_environment.py
"""HiveX UnityEnvironment to dm_env wrapper."""

import numpy as np
from typing import List, Any

import dm_env
from dm_env import specs

from dm_env import Environment, specs
from mlagents_envs.base_env import ActionTuple

from hivex.utils.Hivex_wrapper_utils import UnityEnvironment


class HivexDmEnvWrapper(dm_env.Environment):
    """UnityEnvironment to dm_env wrapper class."""

    def __init__(self, unity_env: UnityEnvironment):
        """Construct a HivexDmEnvWrapper environment.

        Attributes:
            unity_env (UnityEnvironment): Unity environment.
            seed (int): An `int` value, default is 0.
        """
        self.env = unity_env
        """Unity environment."""

        self.env.step()
        """Step the environment once to get specs."""

        # Get name of behavior and environment specs
        self.name = list(self.env.behavior_specs.keys())[0]
        """Behavior name."""
        self.group_spec = self.env.behavior_specs[self.name]
        """Environment specs."""

        # Check for number of agents in scene.
        decision_steps, _ = self.env.get_steps(self.name)
        """Next non-terminal step(s)."""
        self.n_agents = len(decision_steps)
        """Number of agent(s)."""

        # Set action spaces
        # Set discrete action space
        if self.group_spec.action_spec.is_discrete():
            # self.discrete_size > 0
            self.action_size = self.group_spec.action_spec.discrete_size
            """Discrete action space size."""
        # TODO: discrete action flattening?

        # Set continous action space
        # TODO: test with continous actions
        elif self.group_spec.action_spec.is_continuous():
            self.action_size = self.group_spec.action_spec.continuous_size
            """Continous action space size."""

        # TODO: vis observation space
        # Define observation space
        self.observation_space = np.zeros(
            (self.get_vec_obs_size(), self.n_agents), dtype=np.float32
        )
        """Observation space."""

        # Initialize environment
        self.reset_next_step = True
        """Indicate initial step."""

    def reset(self) -> dm_env.TimeStep:
        """Starts a new sequence and returns the first `TimeStep` of this sequence.

        Returns:
            A `TimeStep` namedtuple containing:
            step_type (StepType): A `StepType` of `FIRST`.
            reward (None): `None`, indicating the reward is undefined.
            discount (None): `None`, indicating the discount is undefined.
            observation (np.array): A NumPy array, or a nested dict, list or tuple of arrays. Scalar values that can be cast to NumPy arrays (e.g. Python floats) are also valid in place of a scalar array. Must conform to the specification returned by `observation_spec()`.
        """

        self.env.reset()
        self.reset_next_step = False
        return dm_env.restart(self.observation())

    def step(self, action: List[Any]) -> dm_env.TimeStep:
        """Updates the environment according to the action and returns a `TimeStep`.

        Args:
            actions (np.array): A NumPy array, or a nested dict, list or tuple of arrays corresponding to `action_spec()`.

        Returns:
            A `TimeStep` namedtuple containing:
            step_type (StepType): A `StepType` value.
            reward (np.array): Reward at this timestep, or None if step_type is `StepType.FIRST`. Must conform to the specification returned by `reward_spec()`.
            discount (np.array): A discount in the range [0, 1], or None if step_type is `StepType.FIRST`. Must conform to the specification returned by `discount_spec()`.
            observation (np.ndarray): A NumPy array, or a nested dict, list or tuple of arrays. Scalar values that can be cast to NumPy arrays (e.g. Python floats) are also valid in place of a scalar array. Must conform to the specification returned by `observation_spec()`.
        """
        if self.reset_next_step:
            return self.reset()

        action = np.array(action).reshape((len(action), self.action_size))

        # Construct an `ActionTuple` as this is the action format for the `UnityEnvironment` environment.
        action_tuple = ActionTuple()
        if self.group_spec.action_spec.is_continuous():
            action_tuple.add_continuous(action)
        else:
            action_tuple.add_discrete(action)

        # Set action(s)
        self.env.set_actions(self.name, action_tuple)
        # Step environment with new action(s)
        self.env.step()
        # Return new state(s)
        decision_step, terminal_step = self.env.get_steps(self.name)

        # Check for termination.
        if len(terminal_step) != 0:
            # The agent is done
            self.reset_next_step = True
            return dm_env.termination(
                reward=terminal_step.reward, observation=self.observation()
            )
        else:
            return dm_env.transition(
                reward=decision_step.reward, observation=self.observation()
            )

    def observation_spec(self) -> specs.BoundedArray:
        """Returns the observation spec.

        Returns:
            observation spec (specs.BoundedArray): Returns the observation spec in the form of a `specs.BoundedArray`.
        """
        observation_spec = specs.BoundedArray(
            shape=(self.n_agents, self.group_spec.observation_specs[0].shape[0]),
            dtype=self.observation_space.dtype,
            minimum=-np.inf,
            maximum=np.inf,
        )
        return observation_spec

    def action_spec(self) -> specs.BoundedArray:
        """Returns the action spec.

        Returns:
            action spec (specs.BoundedArray): Returns the action spec in the form of a `specs.BoundedArray`.
        """
        action_spec = specs.BoundedArray(
            shape=(self.n_agents,),  # len(self.group_spec.action_spec[1])
            dtype=int,
            minimum=0,
            maximum=self.group_spec.action_spec[1][0],
            name="action",
        )
        return action_spec

    def observation(self) -> np.array:
        """Returns the observation of the current state of the environment.

        Returns:
            observations (np.array): Returns observations of the current state of the environment in the form of a `np.array`.
        """

        # decision and terminal (if existing) steps for current state of environment
        decision_step, terminal_step = self.env.get_steps(behavior_name=self.name)

        if any(terminal_step.interrupted):
            observation = np.array(terminal_step.obs[0])
        else:
            observation = np.array(decision_step.obs[0])

        return observation

    def reward_spec(self) -> specs.BoundedArray:
        """Returns the reward spec returned by the environment.

        Returns:
            reward spec (specs.BoundedArray): Returns the reward spec in the form of a `specs.BoundedArray`.
        """

        reward_spec = specs.BoundedArray(
            shape=(self.n_agents,),
            dtype=np.float32,
            name="reward",
            minimum=-np.inf,
            maximum=np.inf,
        )

        return reward_spec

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
