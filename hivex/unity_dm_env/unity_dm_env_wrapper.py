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
from typing import List, Any, Tuple, Union

import dm_env
from dm_env import specs
from mlagents_envs.base_env import ActionTuple, DecisionSteps, TerminalSteps

from hivex.utils.wrapper_utils import UnityEnvironment


class HivexDmEnvWrapper(dm_env.Environment):
    """UnityEnvironment to dm_env wrapper class."""

    def __init__(self, unity_env: UnityEnvironment):
        """Construct a HivexDmEnvWrapper environment.

        Attributes:
            unity_env (UnityEnvironment): Unity environment.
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

        # Continous 0 - Discrete 1
        self._action_space = np.ndarray(shape=(self.n_agents, 2), dtype=object)

        # --- Set action spaces ---
        # Set continous action space
        if self.action_is_continuous():
            high = np.array([1] * self.group_spec.action_spec.continuous_size)
            continous_action_space = specs.BoundedArray(
                (self.group_spec.action_spec.continuous_size,),
                dtype=np.float32,
                minimum=-high,
                maximum=high,
            )
            for agent in range(self.n_agents):
                self._action_space[agent][0] = continous_action_space
            """Continous action space size."""

        # Set discrete action space
        if self.action_is_discrete():
            branches = self.group_spec.action_spec.discrete_branches
            """Discrete action branches."""
            discrete_action_space = [
                specs.DiscreteArray(num_values=branch) for branch in branches
            ]

            for agent in range(self.n_agents):
                self._action_space[agent][1] = discrete_action_space
            """Discrete actions."""

        # --- Set observations space ---
        # get all visual observations
        visual_obs = None
        if self.get_vis_obs_count() > 0:
            visual_obs = []
            shapes = self.get_vis_obs_shape()
            for shape in shapes:
                visual_obs.append(
                    specs.BoundedArray(
                        shape=shape, dtype=np.float32, minimum=0, maximum=1
                    )
                )
        """Visual observations."""

        vector_obs = None
        if self.get_vec_obs_size() > 0:
            # for vector observation
            vec_obs_size = self.get_vec_obs_size()
            high = np.array([np.inf] * vec_obs_size)
            vector_obs = specs.BoundedArray(
                shape=(vec_obs_size,), dtype=np.float32, minimum=0, maximum=1
            )
        """Vector observations."""

        # Visual Observations 0 - Vector Observations 1
        self._observation_space = np.ndarray(shape=(self.n_agents, 2), dtype=object)
        for agent in range(self.n_agents):
            # visual observation
            self._observation_space[agent][0] = visual_obs
            # vector observation
            self._observation_space[agent][1] = vector_obs

        # Initialize environment
        # self.reset_next_step = True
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

        self.env.step()

        # self.env.reset()
        # self.reset_next_step = False
        # return dm_env.restart(self.observation())

    def step(self, actions: np.ndarray) -> dm_env.TimeStep:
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
        # if self.reset_next_step:
        #    return self.reset()

        # Construct an `ActionTuple` as this is the action format for the `UnityEnvironment` environment.
        # Dimensions are of (n_agents, continuous_size) and (n_agents, discrete_size)
        action_tuple = ActionTuple()

        if self.action_is_continuous():
            continous_action = np.array([action[0] for action in actions])
            action_tuple.add_continuous(continous_action)
        if self.action_is_discrete():
            discrete_action = np.array([action[1] for action in actions])
            action_tuple.add_discrete(discrete_action)

        # Set action(s)
        if len(self.env._env_state[self.name][0]) != 0:
            self.env.set_actions(self.name, action_tuple)

        # Step environment
        self.env.step()
        # Return new state(s)
        decision_steps, terminal_steps = self.env.get_steps(self.name)

        rewards = np.zeros(self.n_agents)

        # Check for termination.
        if len(terminal_steps) != 0:
            # The agent is done
            # self.reset_next_step = True
            for i, agent_id in enumerate(terminal_steps.agent_id):
                rewards[agent_id] = terminal_steps.reward[i]

            return dm_env.termination(reward=rewards, observation=self.observation())
        else:
            rewards = decision_steps.reward
            return dm_env.transition(reward=rewards, observation=self.observation())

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

        return self._action_space

    def observation(self) -> np.array:
        """Returns the observation of the current state of the environment.

        Returns:
            observations (np.array): Returns observations of the current state of the environment in the form of a `np.array`.
        """

        # decision and terminal (if existing) steps for current state of environment
        decision_step, terminal_step = self.env.get_steps(behavior_name=self.name)

        observations = np.ndarray(shape=(0, 2), dtype=object)

        if len(decision_step) == 0:
            info = terminal_step
            # print("terminal step")
        else:
            info = decision_step
            # print("decision step")

            observations = np.ndarray(shape=(self.n_agents, 2), dtype=object)

            visual_obs = self.get_vis_obs_list(info)
            # print(visual_obs)
            # print(len(visual_obs))
            vector_obs = self.get_vector_obs(info)
            # print(vector_obs)
            # print(len(vector_obs))
            # print("")

            for agent in range(self.n_agents):
                # visual observation
                vis_obs = [obs[agent] for obs in visual_obs]
                observations[agent][0] = vis_obs
                # vector observation
                vec_obs = [obs[agent] for obs in vector_obs]
                observations[agent][1] = vec_obs

        # check if environment is done
        done = isinstance(info, TerminalSteps)

        return (observations, info.reward, done, {"step": info})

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

    def get_vector_obs(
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
            if len(obs) != 0 and len(obs.shape) == 2:
                result.append(obs)
        return np.concatenate(result, axis=1) if len(result) != 0 else result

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

    def get_vis_obs_list(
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
            if len(obs) != 0 and len(obs.shape) == 4:
                result.append(obs)
        return result

    def action_is_continuous(self):
        """Check if environment includes continous actions."""
        return self.group_spec.action_spec.continuous_size > 0

    def action_is_discrete(self):
        """Check if environment includes discrete actions."""
        return self.group_spec.action_spec.discrete_size > 0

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

    def action_space(self) -> np.ndarray:
        """Returns action space.

        Returns:
            action space (gym.Space): Action space `gym.Space`.
        """
        return self._action_space

    def generate_rnd_actions(self) -> np.array:
        actions = np.array(
            [
                [
                    (
                        action_space[0].generate_value() * np.random.rand()
                        if self.action_is_continuous()
                        else None
                    ),
                    (
                        [
                            np.random.randint(action.num_values)
                            for action in action_space[1]
                        ]
                        if self.action_is_discrete()
                        else None
                    ),
                ]
                for action_space in self.action_space()
            ]
        )
        return actions
