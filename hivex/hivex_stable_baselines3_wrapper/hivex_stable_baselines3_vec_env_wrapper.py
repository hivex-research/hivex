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

import numpy as np
from typing import Any, Tuple, Dict, Optional, List, Union, Iterable, Type

from gym import error, spaces, Wrapper, Space
from mlagents_envs.base_env import ActionTuple, DecisionSteps, TerminalSteps
from stable_baselines3.common.vec_env import VecEnv

from hivex.hivex_wrapper_utils.hivex_wrapper_utils import UnityEnvironment


# Define type aliases here to avoid circular import
# Used when we want to access one or more VecEnv
VecEnvIndices = Union[None, int, Iterable[int]]
# VecEnvObs is what is returned by the reset() method
# it contains the observation for each env
VecEnvObs = Union[np.ndarray, Dict[str, np.ndarray], Tuple[np.ndarray, ...]]
# VecEnvStepReturn is what is returned by the step() method
# it contains the observation, reward, done, info for each env
VecEnvStepReturn = Tuple[np.ndarray, np.array, np.array, Dict]
"""VecEnv step result shape."""


class HivexException(error.Error):
    """
    Any error related to the gym wrapper of ml-agents.
    """

    pass


class HivexVecEnvWrapper(VecEnv):
    """UnityEnvironment to baselines3 VecEnv wrapper class."""

    def __init__(self, unity_env: UnityEnvironment):
        """Construct a HivexVecEnvWrapper environment.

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

        self.num_envs = len(decision_steps)
        """Number of agent(s)."""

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

        self.action_space = []
        self.action_space = spaces.Box(
            low=np.array(continous_action_range_min + discrete_action_range_min),
            high=np.array(continous_action_range_max + discrete_action_range_max),
        )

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

        self.observation_space = spaces.Box(
            low=np.array(visual_obs_range_min + vec_obs_range_min),
            high=np.array(visual_obs_range_max + vec_obs_range_max),
            dtype=np.float32,
        )

        self.counter = 0
        """Episode counter."""

        self.total_episode_steps = 0

        self.episode_rewards = np.zeros(self.num_envs)

        self.actions = None

        self.episode_steps = 0
        """Episode step count."""

        self.episode = 0
        """Episode count."""

        super().__init__(self.num_envs, self.observation_space, self.action_space)

    def reset(self) -> VecEnvObs:
        """
        Reset all the environments and return an array of
        observations, or a tuple of observation arrays.

        If step_async is still doing work, that work will
        be cancelled and step_wait() should not be called
        until step_async() is invoked again.

        Returns:
            A `VecEnvObs` namedtuple containing:
            observation (VecEnvObs): Observations of all agent(s) in the form of `np.ndarray`, `Dict[str, np.ndarray]` or `Tuple[np.ndarray, ...]`.
        """

        self.env.step()
        # Step environment

        self.episode_steps = 0
        self.episode_rewards = np.zeros(self.num_envs)

        return self.parse_brain_info()[0]

    def step(self, actions: np.ndarray) -> VecEnvStepReturn:
        """
        Step the environments with the given action

        Args:
            actions (np.ndarray): The action.
        Returns:
            A `VecEnvStepReturn` namedtuple containing:
            observation (VecEnvObs): Observations of all agent(s).
            reward (np.ndarray): Rewards of all agent(s).
            done (np.ndarray): Wheter agent(s) are done or not in the form of `np.ndarray` of `bool`.
            information (List[Dict]): Furhter information for each agent.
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

        Args:
            actions (np.ndarray): Actions.
        """

        if self.num_envs:
            # TODO
            zero_padded_actions = np.zeros(
                (self.num_envs, actions.shape[1]), dtype=np.float32
            )
            zero_padded_actions[: self.num_envs] = actions
            self.actions = zero_padded_actions
        else:
            self.actions = actions

    def step_wait(self) -> VecEnvStepReturn:
        """
        Wait for the step taken with step_async().

        Returns:
            A `VecEnvStepReturn` namedtuple containing:
            observation (VecEnvObs): Observations of all agent(s).
            reward (np.ndarray): Rewards of all agent(s).
            done (np.ndarray): Wheter agent(s) are done or not in the form of `np.ndarray` of `bool`.
            information (List[Dict]): Furhter information for each agent.
        """

        # Construct an `ActionTuple` as this is the action format for the `UnityEnvironment` environment.
        # Dimensions are of (num_envs, continuous_size) and (num_envs, discrete_size)
        action_tuple = ActionTuple()

        # actions[agent][0] continous
        # actions[agent][1] discrete
        if self.action_is_continuous():
            continous_actions = np.array(
                [action[: self.continous_action_count] for action in self.actions]
            )
            action_tuple.add_continuous(continous_actions)
        if self.action_is_discrete():
            discrete_action = np.array(
                [action[self.continous_action_count :] for action in self.actions]
            )
            action_tuple.add_discrete(discrete_action)

        # Set action(s)
        self.env.set_actions(self.name, action_tuple)
        # Step environment with new action(s)
        self.env.step()
        # Return new state(s)
        observations, rewards, dones, info_dict = self.parse_brain_info()

        if any(dones):
            # The agent is done
            self.episode += 1
            self.reset()

            self.counter += 1

            observations, rewards, dones, info_dict = self.parse_brain_info()
        else:
            self.episode_steps += 1

        self.total_episode_steps += 1

        self.episode_rewards += rewards

        # print(f"self.counter {self.counter}")
        # print(f"self.episode_steps {self.episode_steps}")
        # print(f"self.episode {self.episode}")
        # print(f"self.total_episode_steps {self.total_episode_steps}")

        return observations, rewards, dones, info_dict

    def parse_brain_info(self):
        """
        Perform a single step for all agent(s).

        Args:
            info (int): The random seed. May be None for completely random seeding.
            terminal_steps (List[bool]): Bool list whether terminal step is reached.
        """

        decision_steps, terminal_steps = self.env.get_steps(self.name)

        # check if environment is done
        dones = [False] * self.num_envs
        for agent_id in terminal_steps.agent_id:
            dones[agent_id] = True

        observations = []
        if not any(dones):
            visual_obs = self.get_vis_obs_list(decision_steps)
            vector_obs = self.get_vector_obs(decision_steps)
            for agent in range(self.num_envs):
                vis_obs = []
                vec_obs = []
                # visual observation
                if self.get_vis_obs_count() > 0:
                    vis_obs = np.concatenate(
                        [obs[agent].flatten() for obs in visual_obs]
                    )
                # vector observation
                if self.get_vec_obs_size() > 0:
                    vec_obs = vector_obs[agent]

                observations.append(np.concatenate([vec_obs, vis_obs]))

        observations = np.array(observations)

        rewards = np.zeros(self.num_envs)
        if len(decision_steps.reward) > 0:
            rewards = decision_steps.reward

        if any(dones):
            info_dict = [
                dict(episode=dict(r=self.episode_rewards[i], l=self.episode_steps))
                for i in range(self.num_envs)
            ]
            self.reset()
        else:
            info_dict = [dict()] * self.num_envs

        dones = np.array(dones)

        return (observations, rewards, dones, info_dict)

    def close(self) -> None:
        """Closes the environment."""
        # Close the Unity environment
        self.env.close()
        pass

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> List[Any]:
        """
        Return attribute from vectorized environment.

        Args:
            attr_name (str): The name of the attribute whose value to return.
            indices (int): Indices of envs to get attribute from.
        Returns:
            attributes (List[Any]): List of values of 'attr_name' in all environments.
        """
        pass

    def set_attr(
        self, attr_name: str, value: Any, indices: VecEnvIndices = None
    ) -> None:
        """
        Set attribute inside vectorized environments.

        Args:
            attr_name (str): The name of attribute to assign new value.
            value (Any): Value to assign to `attr_name`.
            indices (VecEnvIndices): Indices of envs to assign value.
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

        Args:
            method_name (str): The name of the environment method to invoke.
            method_args: Any positional arguments to provide in the call.
            indices (VecEnvIndices): Indices of envs whose method to call.
            method_kwargs: Any keyword arguments to provide in the call.
        Returns:
            item list (List[Any]): List of items returned by the environment's method call.
        """
        pass

    def env_is_wrapped(
        self, wrapper_class: Type[Wrapper], indices: VecEnvIndices = None
    ) -> List[bool]:
        """
        Check if environments are wrapped with a given wrapper.

        Args:
            wrapper_class (Type[gym.Wrapper]): Wrapper class.
            indices (VecEnvIndices): Indices of envs whose method to call.
        Returns:
            bool list (List[bool]): True if the env is wrapped, False otherwise, for each env queried.
        """
        return [True] * self.num_envs

    def seed(self, seed: Optional[int] = None) -> List[Union[None, int]]:
        """
        Sets the random seeds for all environments, based on a given seed.
        Each individual environment will still get its own seed, by incrementing the given seed.

        Note that all list elements may be None, if the env does not return anything when being seeded.

        Args:
            seed (int): The random seed. May be None for completely random seeding.
        Returns:
            seed list (List[int]): Returns a list containing the seeds for each individual env.
        """
        pass

    def preprocess_single_vis_obs(self, single_visual_obs: np.ndarray) -> np.ndarray:
        """Preprocess single visual observation.

        Args:
            single_visual_obs (np.ndarray): Single visual observation in the form of `np.ndarray`.
        Returns:
            single_visual_obs (np.ndarray): Processed single visual observation in the form of `np.ndarray`.
        """
        if self.uint8_visual:
            return (255.0 * single_visual_obs).astype(np.uint8)
        else:
            return single_visual_obs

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
            if len(obs.shape) == 4:
                result.append(obs)
        return result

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

    def action_is_continuous(self):
        """Check if environment includes continous actions."""
        return self.group_spec.action_spec.continuous_size > 0

    def action_is_discrete(self):
        """Check if environment includes discrete actions."""
        return self.group_spec.action_spec.discrete_size > 0
