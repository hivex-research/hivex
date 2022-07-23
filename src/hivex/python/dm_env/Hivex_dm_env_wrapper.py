# pylint: disable=g-bad-file-header
# Copyright 2019 The dm_env Authors. All Rights Reserved.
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
# Taken and modified for HiveX from:
# https://github.com/deepmind/dm_env/blob/master/examples/catch.py


"""Catch reinforcement learning environment."""

# from hivex.python.Hivex_wrapper_utilities import *
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from typing import List, Any

import dm_env
from dm_env import specs
import numpy as np

_ACTIONS = (-1, 0, 1)  # Left, no-op, right.

# TODO: ADJUST EVERYTHING! THIS IS JUST COPY PASTE!
class HivexDmEnvWrapper(dm_env.Environment):
    # TODO:
    """A Catch environment built on the `dm_env.Environment` class.

    The agent must move a paddle to intercept falling balls. Falling balls only
    move downwards on the column they are in.

    The observation is an array shape (rows, columns), with binary values:
    zero if a space is empty; 1 if it contains the paddle or a ball.

    The actions are discrete, and by default there are three available:
    stay, move left, and move right.

    The episode terminates when the ball reaches the bottom of the screen.
    """

    def __init__(self, env: UnityEnvironment, seed: int = 1):
        """Initializes a new Catch environment.

        Args:
          rows: number of rows.
          columns: number of columns.
          seed: random seed for the RNG.
        """
        self.env = env

        # Take a single step so that the brain information will be sent over
        if not self.env.behavior_specs:
            self.env.step()

        self.name = list(self.env.behavior_specs.keys())[0]
        self.group_spec = self.env.behavior_specs[self.name]

        # Check for number of agents in scene.
        self.env.reset()
        decision_steps, _ = self.env.get_steps(self.name)
        self.n_agents = len(decision_steps)

        # Set action spaces
        # Set discrete action space
        if self.group_spec.action_spec.is_discrete():
            self.action_size = self.group_spec.action_spec.discrete_size

        # Set continous action space
        # TODO test with continous actions
        elif self.group_spec.action_spec.is_continuous():
            self.action_size = self.group_spec.action_spec.continuous_size

        self.observation_space = np.zeros((8, self.n_agents), dtype=np.float32)

        self._rng = np.random.RandomState(seed)
        self._reset_next_step = True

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
        """Updates the environment according to the action."""
        if self._reset_next_step:
            return self.reset()

        print("")

        action = np.array(action).reshape((len(action), self.action_size))

        action_tuple = ActionTuple()
        if self.group_spec.action_spec.is_continuous():
            action_tuple.add_continuous(action)
        else:
            action_tuple.add_discrete(action)

        self.env.set_actions(self.name, action_tuple)
        self.env.step()
        decision_step, terminal_step = self.env.get_steps(self.name)

        # Check for termination.
        if len(terminal_step) != 0:
            # The agent is done
            self._reset_next_step = True
            return dm_env.termination(
                reward=terminal_step.reward, observation=terminal_step.obs
            )
        else:
            return dm_env.transition(
                reward=decision_step.reward, observation=decision_step.obs
            )

    def observation_spec(self) -> specs.BoundedArray:
        """Returns the observation spec."""

        observation_spec = specs.BoundedArray(
            shape=(self.n_agents, self.group_spec.observation_specs[0].shape[0]),
            dtype=self.observation_space.dtype,
            minimum=-np.inf,
            maximum=np.inf,
        )

        print("")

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

        print("")

        return action_spec

    def _observation(self) -> np.array:
        decision_step, terminal_step = self.env.get_steps(behavior_name=self.name)

        if any(terminal_step.interrupted):
            observation = np.array(terminal_step.obs[0])
        else:
            observation = np.array(decision_step.obs[0])

        print("")

        return observation

    def _get_vec_obs_size(self) -> int:
        result = 0
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 1:
                result += obs_spec.shape[0]
        return result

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

        print("")

        return reward_spec
