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
# Basis for this script was the catch example from the dm_env repository.
# Docstrings have been copied for ease of development.
# https://github.com/deepmind/dm_env/blob/master/examples/catch.py
# https://github.com/deepmind/dm_env/blob/master/dm_env/_environment.py
"""HiveX UnityEnvironment to dm_env wrapper."""

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from typing import List, Any

import dm_env
from dm_env import specs
import numpy as np


class HivexDmEnvWrapper(dm_env.Environment):
    """UnityEnvironment to dm_env wrapper class."""

    def __init__(self, env: UnityEnvironment, seed: int = 0):
        """Construct an HivexDmEnvWrapper environment.

        Attributes:
            env: `UnityEnvironment` environment.
            seed: A `int` value, default is 0.
        """
        self.env = env
        """Unity environment."""

        # Take a single step so that the brain information will be sent over
        if not self.env.behavior_specs:
            self.env.step()
            """Step the environment once to get specs."""

        # Get name of behavior and environment specs
        self.name = list(self.env.behavior_specs.keys())[0]
        """Behavior name."""
        self.group_spec = self.env.behavior_specs[self.name]
        """Environment specs."""

        # Check for number of agents in scene.
        self.env.reset()
        decision_steps, _ = self.env.get_steps(self.name)
        """Next non-terminal step(s)."""
        self.n_agents = len(decision_steps)
        """Number of agent(s)."""

        # Set action spaces
        # Set discrete action space
        if self.group_spec.action_spec.is_discrete():
            self.action_size = self.group_spec.action_spec.discrete_size
            """Discrete action space size."""

        # Set continous action space
        # TODO: test with continous actions
        elif self.group_spec.action_spec.is_continuous():
            self.action_size = self.group_spec.action_spec.continuous_size
            """Continous action space size."""

        # Define observation space
        # TODO: replace 8
        self.observation_space = np.zeros((8, self.n_agents), dtype=np.float32)
        """Observation space size."""

        # Initialize environment states at random
        self._rng = np.random.RandomState(seed)
        """Random for initialization."""
        self._reset_next_step = True
        """Indicate initial step."""

    def reset(self) -> dm_env.TimeStep:
        """Starts a new sequence and returns the first `TimeStep` of this sequence.

        Returns:
        A `TimeStep` namedtuple containing:
            step_type: A `StepType` of `FIRST`.
            reward: `None`, indicating the reward is undefined.
            discount: `None`, indicating the discount is undefined.
            observation: A NumPy array, or a nested dict, list or tuple of arrays.
            Scalar values that can be cast to NumPy arrays (e.g. Python floats)
            are also valid in place of a scalar array. Must conform to the
            specification returned by `observation_spec()`.
        """

        self.env.reset()
        self._reset_next_step = False
        return dm_env.restart(self._observation())

    def step(self, action: List[Any]) -> dm_env.TimeStep:
        """Updates the environment according to the action and returns a `TimeStep`.
        
        Args:
            action: A NumPy array, or a nested dict, list or tuple of arrays
                corresponding to `action_spec()`.

        Returns:
            A `TimeStep` namedtuple containing:
                step_type: A `StepType` value.
                reward: Reward at this timestep, or None if step_type is
                `StepType.FIRST`. Must conform to the specification returned by
                `reward_spec()`.
                discount: A discount in the range [0, 1], or None if step_type is
                `StepType.FIRST`. Must conform to the specification returned by
                `discount_spec()`.
                observation: A NumPy array, or a nested dict, list or tuple of arrays.
                Scalar values that can be cast to NumPy arrays (e.g. Python floats)
                are also valid in place of a scalar array. Must conform to the
                specification returned by `observation_spec()`.
        """
        if self._reset_next_step:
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
            self._reset_next_step = True
            return dm_env.termination(
                reward=terminal_step.reward, observation=self._observation()
            )
        else:
            return dm_env.transition(
                reward=decision_step.reward, observation=self._observation()
            )

    def observation_spec(self) -> specs.BoundedArray:
        """Returns the observation spec."""
        observation_spec = specs.BoundedArray(
            shape=(self.n_agents, self.group_spec.observation_specs[0].shape[0]),
            dtype=self.observation_space.dtype,
            minimum=-np.inf,
            maximum=np.inf,
        )
        return observation_spec

    def action_spec(self) -> specs.BoundedArray:
        """Returns the action spec."""
        action_spec = specs.BoundedArray(
            shape=(self.n_agents,),  # len(self.group_spec.action_spec[1])
            dtype=int,
            minimum=0,
            maximum=self.group_spec.action_spec[1][0],
            name="action",
        )
        return action_spec

    def _observation(self) -> np.array:

        decision_step, terminal_step = self.env.get_steps(behavior_name=self.name)

        if any(terminal_step.interrupted):
            observation = np.array(terminal_step.obs[0])
        else:
            observation = np.array(decision_step.obs[0])

        return observation

    def reward_spec(self):
        """Describes the reward returned by the environment.

        By default this is assumed to be a single float.

        Returns:
        An `Array` spec, or a nested dict, list or tuple of `Array` specs.
        """

        reward_spec = specs.BoundedArray(
            shape=(self.n_agents,),
            dtype=np.float32,
            name="reward",
            minimum=-np.inf,
            maximum=np.inf,
        )

        return reward_spec
